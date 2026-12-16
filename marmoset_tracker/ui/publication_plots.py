from __future__ import annotations

from collections import defaultdict
import math
import os
from pathlib import Path
import tempfile
from textwrap import fill
from typing import TYPE_CHECKING

import numpy as np

from ..pose_model import PoseDatasetRecord
from ..track_analysis import TrackSample, is_track_boundary

if TYPE_CHECKING:
    from .analysis.project_analysis import RecordingPlot


_COLORS = {"red": "#e2362c", "green": "#1eb056", "yellow": "#bf9200", "blue": "#2957cc"}
_FORMATS = {".png": "png", ".svg": "svg", ".pdf": "pdf"}


def _line_values(values, break_frames=frozenset()):
    """Keep consecutive measurements connected and leave gaps as gaps."""
    x, y = [], []
    previous = None
    for frame, value in values:
        if previous is not None and (frame != previous + 1 or int(frame) in break_frames):
            x.append(float("nan"))
            y.append(float("nan"))
        x.append(frame)
        y.append(value)
        previous = frame
    return x, y


def _isolated_values(values, break_frames=frozenset()):
    result = []
    for index, (frame, value) in enumerate(values):
        before = index > 0 and frame == values[index - 1][0] + 1 and int(frame) not in break_frames
        after = (index + 1 < len(values) and values[index + 1][0] == frame + 1
                 and int(values[index + 1][0]) not in break_frames)
        if not before and not after:
            result.append((frame, value))
    return result


def _trajectory_values(samples, connected):
    x, y, z = [], [], []
    previous = None
    for sample in sorted(samples, key=lambda item: item.frame):
        if previous is not None and not connected(previous, sample):
            x.append(float("nan"))
            y.append(float("nan"))
            z.append(float("nan"))
        x.append(sample.x)
        y.append(sample.y)
        z.append(sample.z)
        previous = sample
    return x, y, z


def _format_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for name in ("left", "bottom"):
        ax.spines[name].set_linewidth(1.7)
    ax.tick_params(direction="out", width=1.1, length=4, labelsize=8)


def _scene_xy(scene, x, y, z):
    """Vectorized version of the interactive Scene3D orthographic projection."""
    x = np.clip(np.asarray(x, dtype=float), 0, scene.cage_x)
    y = np.clip(np.asarray(y, dtype=float), 0, scene.cage_y)
    z = np.clip(np.asarray(z, dtype=float), 0, scene.cage_z)
    px = scene.offset.x() + scene.scale * (scene.x_unit.x() * x + scene.y_unit.x() * y + scene.z_unit.x() * z)
    py = scene.offset.y() + scene.scale * (scene.x_unit.y() * x + scene.y_unit.y() * y + scene.z_unit.y() * z)
    return px, py


def _format_3d(ax, cage, azimuth, elevation):
    # Drawing the interactive view's projection as vector paths keeps its
    # exact camera direction and lets axis labels stay clear of the cage.
    from .analysis.analysis_view import Scene3D

    scene = Scene3D(1000, 1200, cage, azimuth=azimuth, elevation=elevation)
    ax.set_xlim(-100, 1100)
    ax.set_ylim(1300, -100)
    ax.set_aspect("equal")
    ax.set_axis_off()
    corners = {(x, y, z): _scene_xy(scene, x * cage["x"], y * cage["y"], z * cage["z"])
               for x in (0, 1) for y in (0, 1) for z in (0, 1)}
    edges = [((0, 0, 0), (1, 0, 0)), ((1, 0, 0), (1, 1, 0)),
             ((1, 1, 0), (0, 1, 0)), ((0, 1, 0), (0, 0, 0)),
             ((0, 0, 1), (1, 0, 1)), ((1, 0, 1), (1, 1, 1)),
             ((1, 1, 1), (0, 1, 1)), ((0, 1, 1), (0, 0, 1)),
             ((0, 0, 0), (0, 0, 1)), ((1, 0, 0), (1, 0, 1)),
             ((1, 1, 0), (1, 1, 1)), ((0, 1, 0), (0, 1, 1))]
    for start, end in edges:
        first, last = corners[start], corners[end]
        ax.plot((first[0], last[0]), (first[1], last[1]), color="#b5b5b5", linewidth=0.7, zorder=0)
    origin = corners[(0, 0, 0)]
    for endpoint in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        end = corners[endpoint]
        ax.plot((origin[0], end[0]), (origin[1], end[1]), color="#333333", linewidth=1.1, zorder=1)
    for endpoint, label, offset, alignment in (
        ((1, 0, 0), f"X {cage['x']:g} mm", (5, -7), "left"),
        ((0, 1, 0), f"Y {cage['y']:g} mm", (-5, -7), "right"),
        ((0, 0, 1), f"Z {cage['z']:g} mm", (5, 4), "left"),
    ):
        ax.annotate(label, xy=corners[endpoint], xytext=offset, textcoords="offset points",
                    ha=alignment, va="center", fontsize=8, annotation_clip=False)
    return scene


def export_publication_plot(
    plot_key: str,
    samples: list[TrackSample],
    cage_size_mm: dict,
    path: Path,
    labels: tuple[str, ...] | None = None,
    azimuth: float = 25,
    elevation: float = 23,
    radius_mm: float = 0.0,
) -> None:
    """Export one complete 3D-analysis plot from its track data, not the preview."""
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure
    from .analysis.analysis_view import (
        HeatmapPlot, HeightHistogramPlot,
        _bin_index, _connected_track_step, _mean_sem,
        _movement_series_by_label, _ordered_labels, _pair_distance_series,
    )

    destination = Path(path)
    file_format = _FORMATS.get(destination.suffix.lower())
    if file_format is None:
        raise ValueError("Choose a PNG, SVG, or PDF file.")
    if plot_key == "height":
        plot_key = "height_histogram"
    if plot_key not in {"trajectory", "height_histogram", "heatmap", "movement", "movement_sem", "inter_distance"}:
        raise ValueError("Unknown plot type.")
    if plot_key == "inter_distance":
        labels = ("red", "green") if labels is None else labels
        if len(labels) != 2 or labels[0] == labels[1]:
            raise ValueError("Choose two different animals for pairwise distance.")
    selected = [sample for sample in samples if labels is None or sample.label in labels]
    if not selected:
        raise ValueError("There are no track coordinates for the selected data.")
    if any(not all(math.isfinite(float(v)) for v in (s.x, s.y, s.z)) for s in selected):
        raise ValueError("Track coordinates contain a non-finite value.")
    cage = {axis: float(cage_size_mm.get(axis, default))
            for axis, default in (("x", 816.0), ("y", 700.0), ("z", 1736.0))}
    if any(not math.isfinite(value) or value <= 0 for value in cage.values()):
        raise ValueError("Cage dimensions must be positive finite values.")
    plot_labels = _ordered_labels(selected)
    style = {
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
        "axes.linewidth": 1.7, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "legend.frameon": False, "svg.fonttype": "none",
        "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white",
    }
    with rc_context(style):
        fig = Figure(figsize=(5.4, 4.2), facecolor="white")
        FigureCanvasAgg(fig)
        fig.subplots_adjust(left=0.16, right=0.95, bottom=0.18, top=0.90)
        try:
            if plot_key == "trajectory":
                ax = fig.add_subplot(111)
                fig.subplots_adjust(left=0.08, right=0.92, bottom=0.14, top=0.90)
                scene = _format_3d(ax, cage, azimuth, elevation)
                for label in plot_labels:
                    group = sorted((sample for sample in selected if sample.label == label), key=lambda item: item.frame)
                    x, y, z = _trajectory_values(group, _connected_track_step)
                    color = _COLORS.get(label, "#555555")
                    px, py = _scene_xy(scene, x, y, z)
                    ax.plot(px, py, color=color, linewidth=0.9, label=label)
                    isolated = [sample for i, sample in enumerate(group)
                                if (i == 0 or not _connected_track_step(group[i - 1], sample))
                                and (i == len(group) - 1 or not _connected_track_step(sample, group[i + 1]))]
                    if isolated:
                        points = _scene_xy(scene, [s.x for s in isolated], [s.y for s in isolated], [s.z for s in isolated])
                        ax.scatter(*points, c=color, s=6)
                ax.set_title("3D trajectory")
                ax.legend(loc="upper left")
            elif plot_key == "height_histogram":
                ax = fig.add_subplot(111)
                _format_axes(ax)
                edges = np.linspace(0, cage["z"], HeightHistogramPlot.BINS_Z + 1)
                width = edges[1] - edges[0]
                for index, label in enumerate(plot_labels):
                    values = np.clip([s.z for s in selected if s.label == label], 0, cage["z"])
                    counts, _ = np.histogram(values, bins=edges)
                    percent = counts * (100.0 / len(values))
                    ax.bar(edges[:-1] + index * width / len(plot_labels), percent,
                           width=width / len(plot_labels) * 0.88, align="edge",
                           color=_COLORS.get(label, "#555555"), alpha=0.7, label=label)
                ax.set_xlim(0, cage["z"])
                ax.set_xlabel("Z height (mm)")
                ax.set_ylabel("Frames (%)")
                ax.set_title("Z height distribution")
                ax.legend()
            elif plot_key == "heatmap":
                counts = defaultdict(lambda: defaultdict(int))
                bins = (HeatmapPlot.BINS_X, HeatmapPlot.BINS_Y, HeatmapPlot.BINS_Z)
                for sample in selected:
                    key = tuple(_bin_index(value, cage[axis], count)
                                for value, axis, count in zip((sample.x, sample.y, sample.z), ("x", "y", "z"), bins))
                    counts[sample.label][key] += 1
                maximum = max(count for group in counts.values() for count in group.values())
                norm = Normalize(vmin=0, vmax=maximum)
                fig.set_size_inches(max(5.4, 4.1 * len(plot_labels)), 4.7)
                fig.subplots_adjust(left=0.05, right=0.94, bottom=0.13, top=0.9)
                axes = []
                for index, label in enumerate(plot_labels):
                    ax = fig.add_subplot(1, len(plot_labels), index + 1)
                    axes.append(ax)
                    scene = _format_3d(ax, cage, azimuth, elevation)
                    cells = list(counts[label].items())
                    positions = [[(key[i] + 0.5) / bins[i] * cage[axis]
                                  for key, _count in cells] for i, axis in enumerate(("x", "y", "z"))]
                    cell_counts = [count for _key, count in cells]
                    dots = ax.scatter(*_scene_xy(scene, *positions), c=cell_counts,
                                      s=[10 + 110 * count / maximum for count in cell_counts],
                                      cmap="viridis", norm=norm, alpha=0.85, linewidths=0)
                    ax.set_title(f"{label}: 3D occupancy")
                fig.colorbar(dots, ax=axes, shrink=0.62, pad=0.06, label="Frames per bin")
            elif plot_key in {"movement", "movement_sem"}:
                series = _movement_series_by_label(selected, radius_mm)
                radius_note = f" ({radius_mm:g} mm jitter radius)" if radius_mm else ""
                if not series:
                    raise ValueError("No consecutive-frame movement is available for the selected data.")
                ax = fig.add_subplot(111)
                _format_axes(ax)
                if plot_key == "movement":
                    for label in plot_labels:
                        values = series.get(label)
                        if values:
                            x, y = _line_values(values)
                            ax.plot(x, y, linewidth=0.8, color=_COLORS.get(label, "#555555"), label=label)
                            isolated = _isolated_values(values)
                            if isolated:
                                ax.scatter(*zip(*isolated), s=6, color=_COLORS.get(label, "#555555"))
                    ax.set_ylim(bottom=0)
                    ax.set_xlabel("Frame")
                    ax.set_ylabel("Movement (mm/frame)")
                    ax.set_title("3D movement per frame" + radius_note)
                    ax.legend()
                else:
                    names = [label for label in plot_labels if label in series]
                    for index, label in enumerate(names):
                        mean, sem, count = _mean_sem([value for _frame, value in series[label]])
                        ax.bar(index, mean, color=_COLORS.get(label, "#555555"), alpha=0.7, width=0.55)
                        if count >= 2:
                            ax.errorbar(index, mean, yerr=sem, color="#222222", capsize=3, linewidth=1, fmt="none")
                        annotation = f"n={count} steps" if count >= 2 else "n=1 step\nSEM unavailable"
                        ax.annotate(annotation, (index, mean + sem), xytext=(0, 5),
                                    textcoords="offset points", ha="center", fontsize=8)
                    ax.set_xticks(range(len(names)), names)
                    if len(names) == 1:
                        ax.set_xlim(-0.8, 0.8)
                    ax.set_xlabel("Label")
                    ax.set_ylabel("Movement (mm/frame)")
                    ax.set_title("Mean movement ± SEM" + radius_note)
                    fig.subplots_adjust(bottom=0.25)
                    fig.text(0.5, 0.035, "SEM and n describe steps within each track, not independent animals.",
                             ha="center", va="bottom", fontsize=7)
            else:
                values = _pair_distance_series(selected, labels)
                if not values:
                    raise ValueError(f"No shared frames for {labels[0]} and {labels[1]}.")
                breaks = {s.frame for s in selected if is_track_boundary(s.status)}
                x, y = _line_values(values, breaks)
                ax = fig.add_subplot(111)
                _format_axes(ax)
                ax.plot(x, y, color="#7e57c2", linewidth=0.8)
                isolated = _isolated_values(values, breaks)
                if isolated:
                    ax.scatter(*zip(*isolated), s=6, color="#7e57c2")
                ax.set_xlabel("Frame")
                ax.set_ylabel("Distance (mm)")
                ax.set_title("–".join(labels).capitalize() + " distance")

            _save_figure(fig, destination, file_format, bbox_inches="tight", pad_inches=0.10)
        finally:
            fig.clear()


def _save_figure(fig, destination: Path, file_format: str, **options) -> None:
    # Keep an existing figure intact if rendering fails.
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=destination.suffix, delete=False) as output:
        temporary = Path(output.name)
    try:
        fig.savefig(temporary, format=file_format, dpi=300, facecolor="white", **options)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


# Match the large-text ladder figures. Other groups keep their assigned plot colors.
_LADDER_COLORS = {"PRE": "#555555", "MPTP": "#2957cc", "L-DOPA1h": "#e2362c", "L-DOPA24h": "#1b9960"}


_COMPARISON_STYLE = {
    "font.family": ["Arial", "Malgun Gothic", "DejaVu Sans"], "text.parse_math": False,
    "axes.titlesize": 28, "axes.titleweight": "bold", "axes.titlepad": 18,
    "axes.labelsize": 26, "axes.linewidth": 2.3, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelsize": 24, "ytick.labelsize": 24, "xtick.major.size": 6, "ytick.major.size": 6,
    "xtick.major.width": 1.7, "ytick.major.width": 1.7, "xtick.major.pad": 7, "ytick.major.pad": 7,
    "legend.fontsize": 18, "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
    "figure.constrained_layout.w_pad": 0.15, "figure.constrained_layout.h_pad": 0.15,
}


def _pose_spatial(ax, record: PoseDatasetRecord, view, heatmap: bool) -> None:
    from matplotlib.ticker import MaxNLocator

    roi = record.unit == "ROI%"
    x_upper, y_upper = max(1e-6, record.x_upper), max(1e-6, record.y_upper)
    ax.set_xlabel("X (% ROI width)" if roi else f"X ({record.unit})")
    ax.set_ylabel("Y (% ROI height)" if roi else f"Y ({record.unit})")
    ax.set_xlim(0, x_upper)
    ax.set_ylim(0, y_upper)
    if roi:
        ax.set_box_aspect(2.8)
        ax.set_xticks([0, 50, 100])
    else:
        ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    if heatmap:
        ax.set_title("2D occupancy heatmap")
        plot = view.heatmap_plot
        counts = np.zeros((plot.BINS_Y, plot.BINS_X))
        for track in plot.occupancy_counts(record.centroids, x_upper, y_upper).values():
            for (x, y), count in track.items():
                # Qt counts rows from the top. Data coordinates increase from the bottom.
                counts[-1 - y, x] += count
        percent = np.ma.masked_equal(counts, 0) * (100 / counts.sum())
        cells = ax.pcolormesh(np.linspace(0, x_upper, plot.BINS_X + 1),
                              np.linspace(0, y_upper, plot.BINS_Y + 1), percent, cmap="viridis", vmin=0)
        colorbar = ax.figure.colorbar(cells, ax=ax, shrink=0.74, pad=0.06)
        colorbar.set_label("Centroids (%)")
        colorbar.locator = MaxNLocator(4)
        colorbar.update_ticks()
        return

    ax.set_title("2D centroid trajectory")
    condition_color = view.condition_colors.get(record.condition)
    color = condition_color.name() if condition_color else _COLORS["blue"]
    tracks = defaultdict(list)
    for point in record.centroids:
        tracks[point.track].append(point)
    for points in tracks.values():
        points.sort(key=lambda p: p.frame)
        coords = np.array([(p.x, p.y) for p in points], dtype=float)
        gaps = np.diff([p.frame for p in points]) != 1
        path = np.insert(coords, np.flatnonzero(gaps) + 1, np.nan, axis=0)
        ax.plot(*path.T, color=color, linewidth=0.55, alpha=0.75)
        isolated = np.r_[True, gaps] & np.r_[gaps, True]
        if isolated.any():
            ax.scatter(*coords[isolated].T, s=5, color=color)
        ax.scatter(*coords[[0, -1]].T, s=[35, 70], color=color, edgecolors="white", linewidths=0.9, zorder=3)


def _mean_bar(ax, index, mean, sem, color) -> None:
    from matplotlib.colors import to_rgba

    ax.bar(index, mean, width=0.66, color=to_rgba(color, 0.42), edgecolor=color, linewidth=1.8)
    if sem is not None:
        ax.errorbar(index, mean, yerr=sem, fmt="none", ecolor="#222222",
                    capsize=7, capthick=2, elinewidth=2, zorder=3)


def _pose_means(ax, plot, colors) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    names = list(plot.means)
    peak = max(max(values) for values in plot.means.values())
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, (peak or 1) * (1.42 if plot.reference else 1.10))
    ax.set_ylabel("Steps (%)" if plot.threshold is not None else f"Movement ({plot.unit}/frame)")
    ax.yaxis.set_major_locator(MaxNLocator(5))
    if plot.threshold is not None and ax.get_ylim()[1] > 100:
        # Keep headroom for the test labels without implying percentages above 100.
        ax.set_yticks(range(0, 101, 20))
        ax.spines["left"].set_bounds(0, 100)
    ax.set_title(plot.title, pad=36 if plot.reference else 18)
    if plot.reference:
        summary = plot._anova_label() if plot.anova else "Paired t-test"
        ax.text(0.5, 1.03, f"{summary}   ·   Holm across {plot.test_count} tests",
                transform=ax.transAxes, fontsize=14, va="bottom", ha="center")
    labels = []
    for index, (name, values) in enumerate(plot.means.items()):
        color = colors[name]
        mean, sem, n = plot.stats[name]
        _mean_bar(ax, index, mean, sem if n >= 2 else None, color)
        offsets = plot.point_offsets(n)
        ax.scatter(index + 0.66 * offsets, values, s=52, facecolors="white", edgecolors=color,
                   linewidths=1.5, zorder=4, clip_on=False)
        labels.append(f"{name}\nn={n}")
        if plot.reference:
            note = plot._comparison_label(name, True).replace("No variation in differences", "No variation\nin differences")
            if not plot.anova and name in plot.comparisons:
                note += f"\nPairs = {plot.comparisons[name].pairs}"
            ax.text(index, 0.99, note, transform=ax.get_xaxis_transform(), fontsize=14,
                    va="top", ha="center", color="#333333")
    ax.set_xticks(range(len(names)), labels)
    if max(map(len, names)) > 10 or len(names) > 6:
        ax.tick_params(axis="x", labelsize=16)
        for label in ax.get_xticklabels():
            label.set_rotation(32)
            label.set_ha("right")
    if any(len(values) > 1 for values in plot.means.values()):
        handles = [Patch(facecolor="#dddddd", edgecolor="#333333", label="Mean ± SEM"),
                   Line2D([], [], marker="o", linestyle="none", color="#333333", markerfacecolor="white",
                          markersize=9, label=plot.sample)]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.24),
                  ncols=2, fontsize=16, handletextpad=0.2)


def export_recording_figure(plot: RecordingPlot, destination: Path) -> None:
    """Draw a Project Analysis comparison from the same observations and tests as the Qt chart."""
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    bars = plot.result.bars
    order = {key: i for i, key in enumerate(plot.recordings)}
    colors = ("#2957cc", "#e2362c", "#1b9960", "#555555", "#8055ad", "#c47b13", "#008283")
    points = defaultdict(list)
    for row in plot.rows:
        points[row["pair_id"]].append(row["value"])

    # Place shorter spans first. Disjoint brackets can share a row.
    spans = [(order[a], order[b], label) for (a, b), label in plot.brackets.items()]
    levels = []
    for left, right, label in sorted(spans, key=lambda span: (span[1] - span[0], span[0])):
        for level in levels:
            if level[-1][1] < left:
                level.append((left, right, label))
                break
        else:
            levels.append([(left, right, label)])

    peak = max(bar.mean + (bar.sem or 0) for bar in bars.values())
    if points:
        peak = max(peak, max(max(values) for values in points.values()))
    peak = peak or 1.0
    names = [fill(name, width=20 if name.isascii() else 10, break_on_hyphens=False)
             for name in plot.recordings.values()]
    extra_lines = max(name.count("\n") for name in names)
    size = (max(10.4, 3.1 * len(order)), 6.5 + 0.47 * len(levels) + 0.3 * extra_lines)
    with rc_context(_COMPARISON_STYLE):
        fig = Figure(figsize=size, layout="constrained")
        FigureCanvasAgg(fig)
        try:
            ax = fig.add_subplot(111)
            ax.set_title(plot.title)
            ax.set_ylabel(f"{'Distance' if plot.pairwise else 'Movement'} ({plot.unit})")
            ax.set_xlim(-0.6, len(order) - 0.4)
            ax.set_ylim(0, peak * (1.05 + 0.13 * len(levels)))
            ticks = MaxNLocator(5).tick_values(0, peak)
            ax.set_yticks(ticks[ticks <= peak * 1.05])
            ax.spines["left"].set_bounds(0, peak * 1.05)
            if peak >= 1000:
                ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            labels = []
            for key, i in order.items():
                bar = bars.get(key)
                name = names[i]
                padding = "\n" * (extra_lines - name.count("\n"))
                labels.append(f"{name}{padding}\nn={bar.n if bar else 0}")
                if bar is None:
                    continue
                color = colors[i % len(colors)]
                _mean_bar(ax, i, bar.mean, bar.sem, color)
                offsets = np.linspace(-0.38, 0.38, bar.n) if bar.n > 1 else np.zeros(1)
                if bar.n > 1 and bar.n % 2:
                    offsets[bar.n // 2] = 0.38 / (bar.n - 1)
                ax.scatter(i + 0.66 * offsets, points[key], s=52, facecolors="white", edgecolors=color,
                           linewidths=1.5, zorder=4, clip_on=False)
            ax.set_xticks(range(len(labels)), labels, fontsize=16 if max(map(len, names)) > 15 else 18)
            for step, level in enumerate(levels):
                y = peak * (1.085 + step * 0.13)
                for left, right, text in level:
                    base = y - peak * 0.026
                    ax.plot([left, left, right, right], [base, y, y, base], color="#222222", linewidth=1.4)
                    stars = text.startswith("*")
                    ax.text((left + right) / 2, y + peak * (-0.02 if stars else 0.009), text,
                            fontsize=21 if stars else 16, ha="center", va="bottom")
            mean = "Mean ± SEM" if any(bar.sem is not None for bar in bars.values()) else "Mean"
            if plot.jitter:
                mean += "   ·   " + plot.jitter
            handles = [Patch(facecolor="#dddddd", edgecolor="#333333", label=mean),
                       Line2D([], [], marker="o", linestyle="none", color="#333333",
                              markerfacecolor="white", markersize=9, label="Animal pair" if plot.pairwise else "Animal")]
            fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), fontsize=16, handletextpad=0.3)
            _save_figure(fig, destination, _FORMATS[destination.suffix.lower()])
        finally:
            fig.clear()


def _pose_distribution(ax, plot, colors, *, ccdf: bool = False) -> None:
    from matplotlib.ticker import NullLocator

    ax.set_title(f"{plot.variable} CCDF" if ccdf else plot.title, fontsize=30)
    ax.set_xlabel(plot.x_label)
    ax.set_ylabel("Steps ≥ threshold (%)" if ccdf else "Probability density")
    if plot.linear_limit is not None:
        # Match the Qt scale, including zero and one decade of linear width.
        ax.set_xscale("symlog", linthresh=plot.linear_limit, linscale=0.9)
        ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(plot.ticks, [f"{tick:.3g}" for tick in plot.ticks])
    for name, curve in plot.density.curves.items():
        if ccdf:
            ax.step(*plot.ccdf_points(name), where="pre", color=colors[name], linewidth=2.8, label=name)
        else:
            ax.plot(plot.density.grid, curve, color=colors[name], linewidth=2.8, label=name)
    ax.set_xlim(0, plot.density.grid[-1])
    y_max = 100 if ccdf else plot.y_max
    ax.set_ylim(0, y_max)
    ax.set_yticks(np.linspace(0, y_max, 6))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e4e4e4", linewidth=0.9)


def export_pose_figure(key: str, view, destination: Path, metric: str | None = None,
                       *, record: PoseDatasetRecord | None = None) -> None:
    """Render the selected 2D charts with the same data, units and tests as the analysis tab."""
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    spatial = key in ("trajectory", "heatmap", "spatial")
    movement_curve = key in ("movement_distribution", "movement_ccdf")
    metric = metric or view.group_panel.metric.currentData()
    mean = view.movement_plots[metric]
    movement = view.movement_densities[metric]
    position = view.body_y_density_plot
    if key == "spatial":
        size = (13, 9)
    elif spatial:
        size = (7.6, 9)
    elif key in ("mean", "comparison"):
        width = max(9.6 if mean.reference else 8.8, 2.5 * len(mean.means))
        size = (max(16, width), 12) if key == "comparison" else (width, 7.6 if mean.reference else 6.5)
    elif movement_curve or key == "position_distribution":
        size = (12, 6.8)
    else:
        raise ValueError("Unknown 2D figure.")
    if movement_curve or key in ("comparison", "position_distribution"):
        # A group can have positions without any steps. The position plot has the complete section order.
        density = (movement if movement_curve else position).density
        names = list(density.curves)
        columns = min(len(names), 4 if max(map(len, names)) <= 10 else max(1, int(size[0] / 5)))
        size = (size[0], size[1] + 0.42 * (math.ceil(len(names) / columns) - 1))
    with rc_context(_COMPARISON_STYLE):
        fig = Figure(figsize=size, layout="constrained")
        FigureCanvasAgg(fig)
        try:
            if spatial:
                record = record or view._selected_record()
                fig.suptitle(record.name, fontsize=19)
                if key != "heatmap":
                    _pose_spatial(fig.add_subplot(121 if key == "spatial" else 111), record, view, False)
                if key != "trajectory":
                    _pose_spatial(fig.add_subplot(122 if key == "spatial" else 111), record, view, True)
            else:
                colors = {name: _LADDER_COLORS.get(name, color.name()) for name, color in mean.colors.items()}
                combined = key == "comparison"
                if combined:
                    grid = fig.add_gridspec(2, 2, height_ratios=(1.3, 1))
                if combined or key == "mean":
                    _pose_means(fig.add_subplot(grid[0, :] if combined else 111), mean, colors)
                if combined or movement_curve:
                    ccdf = movement.show_ccdf if combined else key == "movement_ccdf"
                    _pose_distribution(fig.add_subplot(grid[1, 0] if combined else 111), movement, colors, ccdf=ccdf)
                if combined or key == "position_distribution":
                    _pose_distribution(fig.add_subplot(grid[1, 1] if combined else 111), position, colors)
                if key != "mean":
                    counts = density.subject_counts
                    if combined and counts != movement.density.subject_counts:
                        counts = {}
                    labels = [f"{name} ({n} subject{'s' if n != 1 else ''})" if (n := counts.get(name)) else name
                              for name in names]
                    fig.legend(fig.axes[-1].lines, labels, loc="outside lower center", ncols=columns,
                               fontsize=15 if counts else 18,
                               handlelength=1.6, columnspacing=1.1, handletextpad=0.4)
            _save_figure(fig, destination, _FORMATS[destination.suffix.lower()])
        finally:
            fig.clear()
