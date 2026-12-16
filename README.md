# Marmoset Tracking QA

This PyQt6 desktop app reconstructs 3D movement from paired SIDE/TOP videos
and analyzes 2D pose tracks from CSV files. Bring your own recordings or
pose files. The repository contains no videos, datasets, or saved projects.

## Quick start

From the repository folder, use a Python environment with the GUI dependencies.
The app has been tested on Windows with Python 3.9.

```powershell
python -m pip install PyQt6 numpy opencv-python scipy matplotlib
python main.py
```

For video proxy generation, install FFmpeg and make `ffmpeg` available on
your PATH. On Windows, `run_gui.bat` uses the Anaconda `moval` environment
if present and falls back to `python` on PATH.

Choose **3D Tracking** and **Open Video Pair...** to select SIDE and TOP
videos, or **2D Pose** and **Add pose CSVs...** to load pose data.

## Current Workflow

### 3D analysis project

1. Open `3D Tracking > Project`. Use `Project files` to create a `.mtp`
   project or open an existing `.mtp`, `.marmo`, or legacy JSON project.
   Closing the app with a project open restores it on the Project tab at the next launch.
2. Use `Project files > Add Video Pair...` to add SIDE/TOP videos. Double-click
   a name, condition or subject ID to edit it, or select the cell and press
   `F2`. To rename a pair from any column, right-click its row and choose
   `Rename Pair`. Each pair has separate red, green and yellow subject IDs.
3. Select a row to inspect its SIDE and TOP sources and full track result.
   Choose `Open in Tracking`. Check synchronization and
   set all three ROIs in Settings. Each pair's settings are stored in the
   project. Repeat for the pairs to be processed. To reuse settings from a
   previously opened pair, choose `Tracking > Project actions > Restore previous settings`;
   the app verifies that both original videos match before offering to restore
   the saved ROIs and synchronization. Check the restored settings.
4. In Tracking, open `Project actions` and use `Track open pair & save CSV` for one pair or
   `Track configured pairs` for untracked pairs with saved ROIs. Batch tracking
   skips existing CSVs; reprocessing a pair individually asks before replacing
   its CSV. `Stop Batch` stops the queue after the current pair completes.
   Building from the `Pair Analysis` tab also saves the current project pair's result;
   if a result already exists, the app asks before replacing it.
   Long builds show an approximate remaining time and sampled spatial plots;
   feature graphs are available after the complete track is built. Exported
   CSVs and completed plots use all processed frames, not the preview sample.
   In `Pair Analysis`, select a project pair. `Spatial views` shows the trajectory
   beside the occupancy heatmaps. Drag either view to rotate it or double-click
   to reset. In `Movement and distance`, choose two animals above the pairwise
   distance graph to see their 3D separation in frames where both have coordinates.
   Use `Jitter radius` in this tab or `Project Analysis` to adjust movement
   from saved coordinates. With a positive radius the reference position stays
   still inside the radius and follows only the excess displacement outside it.
   Gaps and tracking restarts reset the reference. Both tabs share the radius
   for the session. Choose `Off` for the raw distance. Track CSVs keep their
   original coordinates, and movement figures record the selected radius.
   Open `Height distribution` for the height plots.
   Use `Export` and choose a plot to save a 300 dpi PNG, editable SVG,
   or PDF. A single distance figure uses the two animals selected above the graph. For other
   figures, choose all animals or one color under `Figure labels`. Figure export is disabled
   while tracking is in progress. The export uses complete track data,
   preserves gaps and restart boundaries, and shows the full movement and
   distance ranges, including values above the on-screen plot's clipped range.
   The movement SEM is calculated across consecutive steps within a track,
   not across independent animals. Export requires Matplotlib.
   `Export → All figures for this pair` saves each plot as a separate file.
   `All figures for project` uses each pair's saved track CSV and recorded cage
   dimensions, including imported tracks and results from earlier settings.
   It does not apply the Project Analysis comparison filter or rebuild tracks.
   Choose a filename prefix and format once. Project exports add the pair
   number and name. Both commands use the current view angles, figure labels
   and jitter radius. Distance plots always include every two-label combination
   with at least one shared frame. A three-animal recording can yield eight
   files. The app checks for existing files before writing and reports skipped
   plots. Cancel stops between files and keeps completed figures.
5. `Project Analysis` reads ready CSVs and compares movement and distances
   between animals across recordings. Changing lens correction or
   lens profiles leaves saved coordinates available for comparison, including
   tracks recorded before lens correction was added. Other tracking settings
   must still match the saved result.
   Use `Compare pairs` to choose the recordings. The `Recording comparison`
   graph shows each checked recording by name, in project order, even when
   conditions are unassigned. For both movement metrics, each animal contributes
   one dot per recording, regardless of its number of steps. Bars show the
   mean ± SEM across animals. The table lists the contributing count, mean and
   SEM. A single animal has no SEM.
   In `Pairwise distance`, each dot is the mean 3D distance between two animals
   over their shared SIDE frames. The table lists each combination and frame
   count. Each recording has one bar showing the equally weighted mean ± SEM
   across those pairs. A trio contributes up to three dots. Pairs can share
   animals, so the SEM is descriptive and the distance tests are exploratory.
   The same selection filters the result tables and both graphs. All available
   pairs start checked on first use. The app remembers your choices for each project.
   Select a pair in the results table or use `Inspect pair`,
   then open `Pair over time` for its frame-by-frame values. Hover
   over a bar or point for its values. The `Data notes`
   tab lists excluded results and provenance details. Edit conditions in the Project table.
   In `Project data`, use `Export Selected CSV...` to save a separate copy or
   `Reload results` to reread the project tracks.
   Choose `Project data > Export comparison figures...` to save three separate
   plots for the checked recordings. Choose one filename prefix and PNG (300 dpi),
   SVG or PDF. The suffixes are `_total_movement`, `_mean_movement` (per frame)
   and `_pairwise_distance`. The export uses the current jitter radius for
   movement, plus the selected test and reference for all plots. Each figure
   includes the individual dots and comparison brackets. The overall test
   summary stays in the app. `Descriptive` omits tests. The app checks for
   existing files before saving and reports plots skipped for missing data.
   `Import Track CSV...` links an existing track CSV to the selected pair;
   imported results are marked unverified because the CSV cannot prove its
   video or ROI settings. The source file is not modified.

   In both comparison tabs, each checked recording forms one group. Subject IDs
   and colors do not pair observations across recordings. Choose a method in
   `Test`. The default `One-way ANOVA` reports the overall F and p, followed
   by Tukey HSD comparisons (Tukey–Kramer for unequal sample sizes).
   `Welch t-test` compares means using two-sided tests with Holm adjustment.
   `Descriptive` shows the summaries without tests.

   The table gives the first group mean minus the second and one adjusted
   p-value per comparison. Brackets show only stars when the unrounded adjusted
   p-value is below .05 (`*` below .05, `**` below .01, `***` below .001 and
   `****` below .0001). Otherwise they show only the adjusted p-value.
   `Reference` filters the display
   and keeps the adjustment across all valid comparisons for the metric.
   Tests require at least two observations per recording and some within-group
   variation. ANOVA and Tukey assume equal variances. Both methods assume
   independent observations. Treat results as exploratory when recordings
   include the same animals or animal pairs share individuals.

New `.mtp` projects store the original videos, settings and track CSVs in one
file, so that file can be copied to another computer. Adding videos copies their
full contents and requires enough disk space; it does not alter the source
videos. When opened, embedded videos are temporarily extracted for playback
and tracking, requiring temporary disk space. Legacy JSON projects still link
to videos by their original absolute paths and store CSVs beside the JSON.
The `.mtp` format is specific to this application and is not a MovAl project.
Tracking supports color-labeled **mask videos** and **Markerless (Single)**
for a single dark animal in fixed-camera footage. Movement sums only consecutive observed frame positions, including
interpolated/estimated coordinates; it is not a complete path length when frames
are missing. Distances between animals use frames where both have coordinates.
Compare only recordings with appropriate matching duration and setup.
Review status, synchronization, missing frames and calibration before use.

- Load a matched SIDE + TOP video pair.
- Adjust sync with `UP offset` or `Add Anchor` when the two cameras start at a
  different frame.
- For one unmarked animal, select **Tracking > Mask > Markerless (Single)**
  and choose **Build Track Data**. The worker samples up to 17 frames from
  each video to estimate the background. With **Overlay** on, the box and
  cross mark the detected body and its estimated center during the build
  and when seeking afterwards. Color selections are retained and ignored.
  Markerless v2.1 accounts for horizontal changes in TOP exposure to keep
  dim mesh out of the body box. It favors regions with strong contrast and
  groups nearby body fragments separated by a cage rail. Rebuild older
  results to apply these changes. The project status tooltip identifies them.
  A valid pair of centers is required for a 3D point. Missing observations
  remain gaps. Check shadows, occlusions and long rests in one spot, which
  can hide the animal in the background estimate.
- Detect red, green and yellow masks in both views. For an existing two-color
  pair with a third yellow animal, select `Red + green + yellow` under `Tracking > Mask`.
  Detection and animal selection use the projected cage outline when both faces
  are marked in a view (SIDE front/back or TOP floor/ceiling). A legacy TOP
  footprint alone leaves the full TOP frame available. Rebuild an affected
  video pair to apply the cage outline to previously saved coordinates.
- With no initial animal selection, body-center tracking compares competing
  regions with the preceding and following frames. When SIDE and TOP both
  have two calibrated cage planes, it also projects each possible 3D match
  back into both camera images. A clear view can resolve competing centers
  in the other. If they remain ambiguous, only resolved 2D boxes are shown.
  Body matching v2 also checks pairs with a single candidate in each image.
  A pair whose projected center falls more than one body radius from either
  observation has no measured 3D coordinate. A switch between separate visible
  fragments while the other view stays steady starts a new movement segment.
  The later observation carries `body_candidate_switch` in the track CSV.
  In body matching v3, an isolated jump in SIDE or TOP can be corrected when
  the other camera stays on the body. The tracker checks the preceding and
  following body centers, local color-mask overlap, and the calibration of
  both cameras. The CSV status identifies the corrected view with
  `overlap_center_estimated_side` or `overlap_center_estimated_top`.
  If the selected center switches to a distant part of the same color
  region and both patches remain visible across the transition, the
  tracker can keep the coordinates and exclude that step from movement.
  A fully hidden animal cannot be located in 3D from one view alone.
  Only colors located in both synchronized views receive a 3D coordinate;
  missing frames are skipped without interpolation, even when interpolation is
  enabled in Settings. If TOP has no synchronized frame, it is also skipped.
  For a corrected center, the box and area describe the visible color pixels
  around the estimated position. For ordinary detections, the box, area and
  centroid describe the selected thick body region. Extended
  tails have little influence. Occlusion and large same-color background
  regions can still shift the estimate. Rebuild older tracks to apply this method.
  Inspect both views and the CSV status before comparing results. Use `Clear animal selection` to return
  to this mode and choose the required colors under `Mask colors`.
- To track a specific animal of each color,
  use `Tracking > Animals > Select initial animals...`. At SIDE frame 0 and its
  synchronized TOP frame, choose each color and click inside the animal's torso in
  both views. A color can be omitted in both views for a single-animal video.
  Inspect the resulting boxes in both views before building the track. The
  selection is saved per pair, and changing synchronization may require a new
  selection. Initial selection mode ignores TOP green exclusion regions.
  During playback, return to frame 0 after seeking to restart the live preview.
  Tracking uses only matches observed in both views. After a sustained gap,
  it continues searching near the last known position and automatically
  reconnects only after a candidate is consistent for three view frames.
  Ambiguous or distant candidates remain unconfirmed. These checks do not
  guarantee identity if similar-colored background is nearby; review all
  `auto_reacquired` markers and coverage. Long gaps are not interpolated
  across an automatic reconnection; movement does not cross that boundary.
  Enabled interpolation may still fill shorter gaps and marks them in the CSV.
  Results still missing a selected animal at the end are retained for review
  but excluded from Project Analysis comparisons. If SIDE has no synchronized
  TOP frame, no 3D observation is recorded for that SIDE frame.
  To continue a saved generated `.mtp` result, open its pair and choose
  `Animals > Go to last matched frame`, then `Animals > Reselect & resume here...`. Select every
  originally tracked color in both views. Observations before that frame are
  retained; the later part is replaced only when the resumed build completes.
  A manual restart is recorded in the CSV status; interpolation and movement
  calculations do not cross that boundary. Results remain excluded from
  comparisons if an animal is still lost. Imported CSVs and legacy JSON
  projects cannot be resumed this way. If the saved result or project changes
  during the build, the existing project CSV is not overwritten.
  If the animal's initial mask is connected to same-color background, clicking
  alone cannot separate them; check the detected bounding box carefully.
- In Tracking, use the `Mask` selector above the detections table. For a
  red-only mask, choose `Red only` to avoid detecting green background. The
  color choice is saved for each project pair; changing it marks old results
  as needing retracking. Similar colors inside an active mask can still be
  mistaken for an animal, so inspect both views before analysis.
- To suppress green background while retaining green-animal tracking, choose
  a preset that includes green, then `Animals > Edit TOP green exclusion...`. Click at least three
  points around a background region and choose `Finish region`; repeat for
  additional areas, then save. The orange outlines affect green detection in
  TOP only, not red detection or the coordinate calibration ROIs. The regions
  are saved per project pair. If a green animal overlaps an excluded region,
  its mask can be partly or fully missed; coordinates may then be estimated
  from the other view or interpolated. Check the video, CSV interpolation flags,
  and status before analysis.
  Changing these regions marks an existing project CSV as needing retracking.
- Mark the front and back vertical faces in SIDE and the ceiling and floor in TOP.
  Both cameras use the same eight cage corners. Their projections locate the paired
  body centers in three dimensions. Cage dimensions convert the result to mm.
- The legacy TOP footprint supports the original single-plane calculation. Once
  either explicit TOP plane is picked, complete both before building a track.
- Use **Build Track Data** and save the result to the pair to update Pair Analysis,
  Project Analysis and track CSV exports. Changing a guide marks the saved result
  for rebuilding. New measured rows carry `stereo_top_floor_ceiling` in the status.

## Local settings and controls

Both launchers use the same local `settings/` folder. It is created as needed.
To transfer saved ROIs and the 2D session, copy both `marmoset_*_config.json`
files and `marmoset_pose_session.ini` together. The app stores proxy and pose
caches in `.marmoset_cache/` one directory above the repository.

On startup, click the `3D Tracking` row for paired SIDE/TOP mask videos or
the `2D Pose` row for single-view pose CSVs. From this screen, `Alt+3` and
`Alt+2` open the respective workspaces. You can also use `Tab` and `Enter`.

In 3D Tracking, use `Open Video Pair...` to choose SIDE first and TOP/UP
second. The labeled and raw presets require local files at the paths
defined in `marmoset_tracker/config.py`.

Use the Mode menu to switch workspaces. Open `Help > Quick Guide` (`F1`)
in either mode for the basic workflow. In 3D `Pair Analysis`,
movement SEM describes frame-to-frame measurements within each track, not
independent animals. 2D condition means describe track records; multiple videos
from one animal should not be interpreted as independent animals. Check units
before comparing datasets. Paired tests are available in the 2D
`Movement and position` group view. The other plots are descriptive.

After building 3D track data, `Export > Track CSV...` saves estimated coordinates
in millimeters, zero-based SIDE/TOP frame numbers, interpolation flags, and
status. Review status and synchronization before using the coordinates.
Observed samples from body-center tracking carry `body_center` in the status column.
The Tracking screen's live coordinates do not interpolate missing frames;
the interpolation setting applies when building the track CSV.
For 2D condition plots, different coordinate units are shown separately;
matching pixel units still require comparable camera scale. Movement across
missing frames is excluded. Y position densities use the filtered
analysis centroids.

The app automatically creates same-resolution all-intra MP4 proxy files under
`.marmoset_cache/proxies` on first load for faster frame stepping. Original
videos are not modified.

## 2D Pose Analysis

Use the `2D Pose` mode for pose-estimation outputs from single-view videos.

- The `Data` tab loads one or more CSV/video datasets and previews skeleton
  overlay.
- `Add pose CSVs...` or `Ctrl+O` opens one or more CSV files with columns such as
  `Body_C.x`, `Body_C.y`, and `Body_C.score`.
- The app saves the active mode, ordered CSV paths, selected row and groups
  as they change in `settings/marmoset_pose_session.ini`. Both launchers use this file.
  Restarting in 2D Pose restores the Data tab. If you switch to 3D, the list
  loads when you next open 2D Pose. Removed rows stay out of the list.
- Reopening a CSV uses its last linked video and that video's ROI. For a
  CSV without a saved link, the app looks for a matching MP4 next to it.
  If a linked video is unavailable, hover over its Video cell for the path.
  Reconnect the drive and reopen the app, or use `Set video...` to relink.
- Edit `condition` and, for a single-track dataset, `subject ID` in the Data
  table. These values are saved with the dataset/video settings. Multi-track
  datasets require per-track identification, so subject ID is unavailable.
  Use the subject and condition filters and the Sort menu above the table.
  Use Overlay above the video to inspect the same frame with or without keypoints and ROI outlines.
  The preview uses zero-based video frames when a CSV starts at frame 0 or
  its first timestamp in `elapsed_seconds` matches the zero-based index at
  the video frame rate. Other CSVs use the legacy one-based convention.
  Data filters affect that table only. Analysis has separate filters.
- Coordinate units depend on input and ROI: pixels (`px`), normalized input
  (`norm`), or ROI-relative axes (`ROI%`, each 0–100). ROI% is not physical
  distance and different units must not be compared directly.
- `Analysis > Results & Compare` shows track-level values and condition means,
  plus retained, non-interpolated, interpolated, keypoint-mean, ambiguous and
  missing-frame counts. Choose a unit and metric; the CSV export includes all
  units, input paths, ROI and analysis settings. A missing gap counts only gaps
  between retained points; it is not recording-wide detection coverage.
- `Subjects by condition` shows each recording and the arithmetic mean across
  recordings for each subject/condition, with recording counts. Unassigned or
  multi-track subjects are not combined as one animal. Compare matching units
  and suitable recording durations. `Export filtered rows...` exports the
  displayed track records. In either 2D tab, `Ctrl+E` exports all loaded
  2D track summaries, including rows outside the current filters.
- Distance is the sum of displacements between consecutive retained frames;
  the mean is that sum divided by the number of consecutive steps. Both include
  interpolated points and exclude missing intervals. A missing step is not zero.
  Multiple input rows for the same track and frame are excluded as ambiguous,
  and interpolation does not bridge those ambiguous frames.
  These metrics differ from older versions that bridged missing intervals.
- In `Spatial views`, choose a dataset to see its trajectory and occupancy heatmap.
- In `Spatial views` and `Movement and position`, use `Export figure` at the
  top right to save one plot, separate files or a combined figure as a
  300 dpi PNG, editable SVG or PDF. For separate files, choose a common
  filename and format. The app appends each plot name and checks for
  existing files before writing. Empty plots are disabled.
- In `Spatial views`, choose `Export figure` → `All datasets as separate files`
  to save one trajectory and one heatmap per loaded dataset. For example,
  choosing `Spatial.png` saves `Spatial_01_Sample_trajectory.png` and
  `Spatial_01_Sample_heatmap.png` if Sample is first. Each dataset uses its
  own coordinates, units and axis limits. The list number distinguishes
  identical names. Datasets without centroids are skipped and reported.
  Cancel stops before the next file and keeps completed files.
  The other spatial commands use the selected dataset. Heatmaps report
  the percentage of retained centroids in each cell of the preview's
  32 × 24 grid.
- In `Movement and position` with `Mean movement` selected,
  `Save all seven as separate files` saves the mean, PDF and CCDF for both
  Total and Vertical movement, plus the Y position PDF. The combined
  figure uses the selected metric and distribution. All figures retain the current unit,
  grouping, order and tests.
  The ladder palette uses gray for PRE, blue for MPTP, red for L-DOPA1h
  and green for L-DOPA24h. Figure export requires Matplotlib.
- In `Movement and position`, select `New group...`, then drag one or more
  datasets from the upper left onto a group row below. Ctrl and Shift allow
  multiple selection. Enter or right-click opens the assignment menu. Drop on
  another group to move a dataset, or press Delete in the dataset list to
  unassign it. In the group table, F2 renames a group and Delete removes it.
  Drag a group row to the insertion line or use Alt+Up / Alt+Down to
  reorder the table and all plots. The reference and colors stay
  with their groups. The session saves the order and assignments by CSV path.
  Switching Compare back to `Conditions` leaves assignments intact. Groups apply only to this view.
- With `Mean movement`, the two upper plots show mean movement per frame. `Total` uses
  straight-line distance in the analysis plane. `Vertical` uses the absolute
  change in height, so rises and falls add together. Both means use the same
  valid consecutive frame pairs. A horizontal step contributes zero to
  vertical movement. Bars show means and open dots show individual datasets or
  subjects. Error bars show ±1 SEM (sample SD divided by √n) for n ≥ 2.
  The metric next to `Groups` or `Conditions` sets the table and lower-left
  distribution plot. The session remembers the metric. The lower-right plot
  shows the Y position distribution on a linear axis.
  In ROI% the vertical unit is one percent of the height of the mapped ROI.
  Holm adjustment applies separately within each metric.
- Choose `Steps ≥ threshold` beside Export to compare the percentage of
  valid consecutive steps meeting a cutoff. The default is 0.1 ROI%/frame
  for ROI data. Enter a value and press Enter, or use the spin arrows.
  Both plots use the same cutoff, marked by a dashed line on the distribution.
  The session remembers the selected measure and one cutoff per coordinate unit.
  Each CSV contributes 100 × qualifying steps / valid steps. Each subject
  contributes the average of their CSV percentages within that group.
  Missing IDs, multi-track CSVs and recordings without valid steps are excluded.
  A valid recording with no qualifying steps contributes 0%.
  The bars show the group mean ± SEM across subjects, even in `Descriptive`.
  The lower-right table lists both percentages by subject. Use `Export` to
  save the two plots separately or choose `Subject percentages (CSV)` for
  the unrounded values, threshold, unit and test. RM ANOVA restricts these
  outputs to complete subjects. Holm adjustment does not cover a search
  across multiple thresholds.
- In group comparisons, only assigned datasets in the selected unit contribute.
  With `Mean movement` and `Descriptive`, the summary uses recordings.
  Each point is one CSV mean across all valid consecutive steps from its tracks.
  The bar and Mean column give those CSVs equal weight. The table shows their
  count (n) and sample standard deviation (SD, available for two or more CSVs).
  Counts represent recordings, which may include repeated observations of one animal.
- For repeated observations, give the same subject the same `Subject ID` in
  Data across all recordings. Select `Groups`, choose `Paired t-test` and
  choose a `Reference` group. Each point is now one subject's mean of the
  valid CSV means in that group. The bar, n and sample SD use all subjects
  in that group. Multi-track CSVs and missing IDs are excluded in this mode.
- The paired test compares the selected measure. Each comparison uses only
  subjects present in both groups, matched by ID. The graph reports the
  matched count, two-sided p (SciPy `ttest_rel`) and Holm-adjusted p.
  Adjustment covers all testable pairs within the selected unit. Switching
  the reference changes which results are displayed. Fewer than two pairs
  or constant paired differences leave the p-value unavailable. The test
  assumes independent subjects and approximately normal paired differences.
  Small samples limit interpretation. The GUI requires SciPy (tested with 1.13.1).
- Select `RM ANOVA` for a one-way repeated-measures test of the selected measure.
  The table, charts and post hoc tests use only subjects with valid movement
  in every group in the selected unit. Repeated CSV means are averaged within
  each subject and group. An empty group prevents testing. Hover over the
  mean plot to check included and incomplete IDs.
  The header reports the Greenhouse–Geisser corrected degrees of freedom
  and p-value (GG p). Fewer than two complete subjects, fewer than two groups
  or zero residual variation prevent an F test. Two subjects or fewer subjects
  than groups trigger an exploratory label. Small samples remain uncertain.
  The post hoc labels show two-sided paired t-tests against `Reference`, with
  Holm adjustment across all estimable pairs, regardless of the overall p-value.
- The movement plot defaults to `CCDF`, the percentage of observed steps
  at or above each threshold, including ties. Switch to `PDF` for the
  estimated probability density. Movement and Y position PDFs use a binned
  Gaussian kernel with a shared bandwidth per plot and unit area in the original units.
  Movement plots retain the full range. When marked `symlog`, the horizontal
  axis is linear up to the first positive tick and logarithmic beyond it.
  Hover over a plot to see the weighting, bandwidth and counts.
- Distributions give every subject equal weight within a group. Each valid
  recording contributes equally within that subject, regardless of duration.
  Only single-track CSVs with a Subject ID qualify. If the entire selection
  lacks eligible IDs, descriptive distributions pool observations.
  In `Mean movement`, descriptive bars, dots and SEM use one mean per dataset. For example,
  four recordings of three subjects give four dots and three subjects in the curves.
  For comparisons in pixels, use comparable camera scales, frame rates and recording durations.
  Movement per frame does not measure physical velocity.

## ROI Picking

Open `Settings`.

`Pick SIDE Front ROI`:
click the front/near vertical cage rectangle in this order:
1 ceiling-left, 2 floor-left, 3 floor-right, 4 ceiling-right.

`Pick SIDE Back ROI`:
click the back/far vertical cage rectangle in the same order:
1 ceiling-left, 2 floor-left, 3 floor-right, 4 ceiling-right.

`Pick TOP ceiling ROI` and `Pick TOP floor ROI`

Click the ceiling ends and then the floor ends of the same four posts. For both
planes use the physical order back-left, front-left, front-right, back-right,
with front/back and left/right defined by the SIDE guides. This also applies
when the TOP video is rotated. The legacy footprint's axis setting applies
only to single-plane coordinates.

For frame-based calibration, pick the inner edges where the same physical posts
meet the ceiling and floor in both views. Keep the clicks in the original video.

### Trace camera distortion

In a SIDE or TOP corner picker, keep the four corners and their straight
connections. Choose **Trace edges**. Click the start of one outer rail,
click one or more points along its visible bend and double-click the end.
Alternatively, click the end once and use **Finish curve** or Enter.
Drag a yellow point to adjust it before finishing. Backspace removes the
last point and Esc cancels the current curve. Use one curve per rail.
Trace several long rails on different sides. The yellow curves are shared
by both planes of that view. **Undo edge** and **Clear edges** leave the
corners unchanged. Previously saved freehand traces remain available.

Choose **Refine edges** to find high-contrast rails near the yellow curves
in the current frame. This also works with saved curves. Check that the
green edges follow the intended rails. Only matched rails contribute to
the refined fit. If too few match or the fit fails, the previous curves
and correction stay in place. **Use drawn curves** restores the hand-drawn
fit. After adding or undoing a curve, choose **Refine edges** again.
Save the picker for each camera. Check **Settings > Camera profile** before
building tracks. Trace and edge RMSE measure straightness in pixels for
the drawn and detected curves respectively. They do not measure 3D accuracy.

Manual traces estimate radial distortion about the image center. They apply
to this pair at the traced resolution. While a manual profile exists, a
missing or mismatched view stays uncorrected. Clearing the last profile
restores the automatic 807 preset for SIDE 1080×1920 and TOP 1920×1080
(width × height). Disable **Lens correction** for different optics until
you trace them. Single-plane TOP keeps its original mapping.

The correction applies to corners and observations before 3D reconstruction.
Rebuild existing tracks to apply changes. Corrected samples include
`lens_corrected` in the status.

## Structure

```text
main.py                          # app entry point
run_gui.bat                      # Windows launcher
settings/                        # local 3D and 2D settings and session
marmoset_tracker/
  config.py                      # paths, mask defaults, sync defaults
  sync.py                        # SIDE frame -> TOP frame mapping
  calibration.py                 # ROI normalization and homography helpers
  project_settings.py            # per-video persistent settings
  coordinates.py                 # SIDE/TOP ROI coordinate conversion
  video_io.py                    # OpenCV video reader
  mask_detection.py              # color mask -> components -> bbox/centroid
  exporters.py                   # CSV/JSON export
  pose_model.py                  # 2D pose dataclasses
  pose_io.py                     # pose CSV readers
  pose_analysis.py               # 2D pose centroid/features
  ui/
    main_window.py               # PyQt main window and controls
    tracking_style.py            # shared fonts, colors and styles
    publication_plots.py         # figure exports shared by 3D Tracking and 2D Pose
    analysis/                    # pair and project analysis, charts and time series
    pose/                        # 2D pose data, group comparisons and summaries
    widgets/                     # video panel, controls, ROI and settings dialogs
```
