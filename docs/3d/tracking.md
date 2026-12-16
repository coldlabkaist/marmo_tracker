# Tracking

## 3. Synchronize the Videos

Find a movement you can identify in both views, such as the moment a marmoset
lands on a perch. Pause on that frame in SIDE and adjust **TOP offset** until
TOP shows the same moment.

For example, if the landing occurs at SIDE frame 100 and TOP frame 103,
set **TOP offset** to `+3`. Check another movement near the end of the recording
to make sure the two views still match.

## 4. Set the Cage Size and ROIs

Open **Settings**. Under **Cage Size (mm)**, enter the width (X), depth (Y),
and height (Z).

Under **Coordinate ROIs**, open each picker and click the four corners in
the order shown below. Click **Save** after each set of four points.

| Picker | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| Pick SIDE front ROI | Ceiling left | Floor left | Floor right | Ceiling right |
| Pick SIDE back ROI | Ceiling left | Floor left | Floor right | Ceiling right |
| Pick TOP ceiling ROI | Back left | Front left | Front right | Back right |
| Pick TOP floor ROI | Back left | Front left | Front right | Back right |

Use the SIDE view to decide which posts are at the front and back of the cage.
If the TOP image is rotated, follow the physical posts. For example, point 1
in both TOP pickers should be on the same back-left post, once at the ceiling
and once at the floor.

Click **Save** in **Project Settings**.

## 5. Run Tracking

In the **Tracking** tab, choose a **Mask** setting that matches your videos.

- For color-labeled videos, select the colors used in both views. If the only
  mask is red, choose **Red only**.
- For a single dark animal recorded with fixed cameras, choose **Markerless (Single)**.

Choose **Project actions → Track open pair & save CSV**. The app saves the
track inside the project. Wait for tracking to finish before reviewing the plots.

---

[← Prepare Project](prepare-project.md) · [3D Tracking](../3d-tracking.md) · [View Results →](view-results.md)
