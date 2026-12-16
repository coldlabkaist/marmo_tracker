# Marmoset Tracking
This software supports two types of analysis:
- Reconstruction of three-dimensional trajectories from paired video recordings
- Analysis of two-dimensional pose estimation results

## Installation
Tested on Windows with Python 3.9.

```bash
git clone https://github.com/coldlabkaist/marmo_tracker.git
cd marmo_tracker
```

Install the required packages.

```bash
pip install PyQt6 numpy opencv-python scipy matplotlib
```

FFmpeg is required for video proxy generation.

## Getting Started

Run the following command from the repository directory.

```bash
python main.py
```

Alternatively, Windows users can double-click `run_gui.bat`.
Once the application starts, select one of the two analysis modes.

<img width="628" height="212" alt="image" src="https://github.com/user-attachments/assets/a68b5138-9870-478c-bf61-81ec9ee90793" />

## User guide
- [**3D Tracking**](docs/3d-tracking.md) — Paired side and top video recordings
- **2D Pose** — Single-view pose estimation results (CSV)
