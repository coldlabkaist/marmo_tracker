"""Compare recording means using one value per animal or animal pair."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from math import isfinite, sqrt
from statistics import fmean, stdev

from scipy.stats import f_oneway, ttest_ind_from_stats, tukey_hsd


@dataclass(frozen=True)
class RecordingMean:
    mean: float
    sem: float | None
    n: int


@dataclass
class RecordingComparison:
    bars: dict[str, RecordingMean]
    f_statistic: float | None = None
    p_value: float | None = None
    post_hoc: dict[tuple[str, str], float | None] = field(default_factory=dict)
    message: str = ""


def _summary(values: list[float]) -> RecordingMean:
    n = len(values)
    return RecordingMean(fmean(values), stdev(values) / sqrt(n) if n > 1 else None, n)


def _welch_holm(groups: dict[str, list[float]]) -> dict[tuple[str, str], float | None]:
    """Adjust all estimable two-sided comparisons before filtering the display."""
    stats = {key: (fmean(values), stdev(values), len(values)) for key, values in groups.items()}
    results = dict.fromkeys(combinations(groups, 2))
    ranked = []
    for left, right in results:
        a, b = stats[left], stats[right]
        if a[1] == b[1] == 0:
            continue
        p = float(ttest_ind_from_stats(*a, *b, equal_var=False).pvalue)
        if isfinite(p):
            ranked.append((p, (left, right)))
    adjusted = 0.0
    for index, (p, pair) in enumerate(sorted(ranked)):
        adjusted = min(1.0, max(adjusted, (len(ranked) - index) * p))
        results[pair] = adjusted
    return results


def compare_recordings(recordings: dict[str, str], rows: list[dict], *,
                       test: str = "anova", pairwise: bool = False) -> RecordingComparison:
    if test not in ("none", "welch", "anova"):
        raise ValueError(f"Unknown recording test: {test}")
    # Recording IDs define groups. Subject IDs and tracking colors play no role.
    groups = {key: [] for key in recordings}
    for row in rows:
        key, value = row["pair_id"], row["value"]
        if key in groups and isfinite(value):
            groups[key].append(value)

    result = RecordingComparison({key: _summary(values) for key, values in groups.items() if values})
    if test == "none":
        return result
    if len(groups) < 2:
        result.message = "Select at least two recordings."
    elif any(len(values) < 2 for values in groups.values()):
        unit = "animal pairs" if pairwise else "animals with movement data"
        result.message = f"At least two {unit} are required per recording."
    elif not any(bar.sem for bar in result.bars.values()):
        result.message = "No within-recording variation to estimate a p-value."
    elif test == "welch":
        result.post_hoc = _welch_holm(groups)
    else:
        samples = list(groups.values())
        anova = f_oneway(*samples)
        if not isfinite(anova.statistic) or not isfinite(anova.pvalue):
            result.message = "Insufficient variation for one-way ANOVA."
            return result
        result.f_statistic = float(anova.statistic)
        result.p_value = float(anova.pvalue)
        # Tukey's all-pairs p-values already account for multiple comparisons.
        adjusted = tukey_hsd(*samples).pvalue
        for (i, left), (j, right) in combinations(enumerate(groups), 2):
            p = float(adjusted[i, j])
            result.post_hoc[left, right] = p if isfinite(p) else None
    return result
