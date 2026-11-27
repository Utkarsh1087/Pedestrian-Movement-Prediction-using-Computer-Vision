# Pedestrian Movement Prediction using Computer Vision

A computer vision and state estimation pipeline for **pedestrian detection, multi-object tracking, and future trajectory prediction** in surveillance video streams.

This system integrates **YOLO26s** for object detection, **DeepSORT** with MARS visual embeddings for identity tracking, **Homography Transformation** for ground-plane projection, and an **Extended Kalman Filter (EKF)** for 12-frame future trajectory forecasting.

---

## Architecture & Pipeline

```text
                    +---------------------------+
                    |       Video Stream        |
                    +-------------+-------------+
                                  |
                                  v
                    +---------------------------+
                    |   Pedestrian Detection    |  <-- YOLO26s
                    +-------------+-------------+
                                  |
                                  v
                    +---------------------------+
                    |   Multi-Object Tracking   |  <-- DeepSORT + MARS Features
                    +-------------+-------------+
                                  |
                                  v
                    +---------------------------+
                    | Bottom-Center Extraction  |  (Bounding Box -> Feet Contact)
                    +-------------+-------------+
                                  |
                                  v
                    +---------------------------+
                    | Homography Transformation |  (Image 2D -> Ground Plane 2D)
                    +-------------+-------------+
                                  |
                                  v
                    +---------------------------+
                    | Extended Kalman Filter    |  (State Estimation & Motion Update)
                    +-------------+-------------+
                                  |
                +-----------------+-----------------+
                |                                   |
                v                                   v
+-------------------------------+   +-------------------------------+
| Inverse Homography Projection |   | Quantitative Metric Engine    |
| (Ground -> Image coordinates) |   | (ADE / FDE vs Ground Truth)   |
+---------------+---------------+   +-------------------------------+
                |
                v
+-------------------------------+
| Output Video with Predictions |
+-------------------------------+
```

---

## Mathematical Formulation

The motion dynamics of each pedestrian on the ground plane are modeled using a non-linear Extended Kalman Filter (EKF) with a constant-velocity, coordinated turn rate model:

### State Vector
$$\mathbf{x}_k = \begin{bmatrix} p_x \\ p_y \\ v \\ \theta \\ \omega \end{bmatrix}$$

- $p_x, p_y$: Ground-plane 2D position
- $v$: Linear pedestrian speed
- $\theta$: Heading orientation (radians)
- $\omega$: Turn rate / angular velocity

### State Transition Model
For $\omega \neq 0$:
$$\mathbf{x}_{k+1} = \begin{bmatrix} p_x + \frac{v}{\omega}(\sin(\theta + \omega \Delta t) - \sin\theta) \\ p_y + \frac{v}{\omega}(-\cos(\theta + \omega \Delta t) + \cos\theta) \\ v \\ \theta + \omega \Delta t \\ \omega \end{bmatrix} + \mathbf{w}_k$$

For $\omega \approx 0$ (linear motion):
$$\mathbf{x}_{k+1} = \begin{bmatrix} p_x + v \cos\theta \Delta t \\ p_y + v \sin\theta \Delta t \\ v \\ \theta \\ 0 \end{bmatrix} + \mathbf{w}_k$$

---

## Features

- **Object Detection**: Fast, robust pedestrian bounding box extraction using YOLO26s.
- **Identity Preservation**: DeepSORT association using Mahalanobis distance on Kalman filter predictions combined with deep cosine metric learning on MARS re-identification embeddings.
- **Perspective Rectification**: Planar homography conversion mapping 2D video pixel footprints to real-world ground-plane metric coordinates.
- **Trajectory Forecasting**: Recursive EKF updates generating 12-frame ahead position predictions.
- **Comprehensive Evaluation**: Automated benchmark calculating **Average Displacement Error (ADE)** and **Final Displacement Error (FDE)** against ground-truth trajectories.
- **Latency Benchmarking**: Dedicated profiler measuring predictor execution time separate from detection and rendering.

---

## Project Structure

```text
Pedestrian Movement Prediction using Computer Vision/
├── deep_sort/               # DeepSORT tracking algorithms and association metrics
├── Resources/
│   ├── homographies/        # Scene calibration homography matrices
│   ├── annotations/         # Ground truth object annotations (e.g. VIRAT)
│   └── videos_original/     # Video recordings
├── src/
│   ├── tracking system.py   # Primary CLI entry point
│   ├── track.py             # Main video processing and evaluation loop
│   ├── tracking_core.py     # YOLO26s and DeepSORT tracker interface
│   ├── ekf.py               # EKF state estimation and trajectory forecasting
│   ├── homography.py        # Coordinate transformations (image <-> ground plane)
│   ├── forecast.py          # Trajectory rendering and ground-truth pairing
│   ├── estimate_r.py        # Offline sensor/detection covariance calibration
│   ├── evaluate.py          # Quantitative ADE/FDE metrics evaluation
│   ├── latency.py           # Execution latency measurement
│   └── test_*.py            # Unit test suite
├── requirements.txt         # Python dependencies
├── LICENSE                  # MIT License
└── README.md                # Project documentation
```

---

## Installation & Setup

### 1. Prerequisites
- Python 3.10+ (Tested on Python 3.10 and Python 3.13)
- CUDA-compatible GPU (recommended, but CPU inference is fully supported)

### 2. Environment Setup
```bash
# Clone the repository
git clone https://github.com/Utkarsh1087/Pedestrian-Movement-Prediction-using-Computer-Vision.git
cd Pedestrian-Movement-Prediction-using-Computer-Vision

# Create and activate virtual environment
python -m venv .venv

# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Verify Installation with Unit Tests
Run the automated test suite covering EKF calculations, matrix transformations, tracking, and evaluation:
```bash
python -B -m unittest discover -s src -t . -p "test_*.py"
```

---

## Usage Guide

### 1. Sensor Noise Calibration (Optional)
Calibrate the observation noise covariance matrix $R$ using ground-truth annotations on a calibration clip:
```bash
python src/estimate_r.py --source Resources/videos_original/VIRAT_S_010201_00_000000_000053.mp4 --device 0 --imgsz 960
```

### 2. Video Tracking & Trajectory Prediction
Run real-time inference on a video stream:
```bash
python "src/tracking system.py" --source Resources/videos_original/sample_video.mp4 --device 0
```
*(For CPU execution, pass `--device cpu`)*

### 3. Quantitative Evaluation
Evaluate prediction accuracy (ADE/FDE) against dataset ground truth:
```bash
python "src/tracking system.py" \
    --source Resources/videos_original/sample_video.mp4 \
    --device 0 \
    --evaluate \
    --measure-predictor-latency
```
Evaluation metrics are logged to `runs/evaluation/` as JSON summaries.

---

## Evaluation Metrics

| Metric | Definition | Purpose |
|---|---|---|
| **ADE (Average Displacement Error)** | $\frac{1}{N \cdot T} \sum_{i=1}^N \sum_{t=1}^T \|\hat{p}_t^{(i)} - p_t^{(i)}\|_2$ | Measures average trajectory drift over the 12-frame horizon. |
| **FDE (Final Displacement Error)** | $\frac{1}{N} \sum_{i=1}^N \|\hat{p}_T^{(i)} - p_T^{(i)}\|_2$ | Measures accuracy at the final predicted point ($t = 12$). |
| **Predictor Latency** | Microseconds per prediction step | Measures computation overhead of the EKF pipeline. |

---

## References & Credits

This project builds upon established computer vision and tracking research:
- **DeepSORT**: Wojke, Bewley, and Paulus, *Simple Online and Realtime Tracking with a Deep Association Metric*, ICIP 2017. ([Paper](https://arxiv.org/abs/1703.07402))
- **YOLO**: Ultralytics YOLO vision models. ([Ultralytics](https://github.com/ultralytics/ultralytics))
- **VIRAT Dataset**: Large-scale benchmark dataset for surveillance event detection and tracking. ([VIRAT](https://viratdata.org/))
- Upstream baseline reference: [smChu/trajectory_prediction](https://github.com/smChu/trajectory_prediction).

---

## License

This project is licensed under the [MIT License](LICENSE).
Third-party components under `deep_sort/` carry their original permissive licenses as detailed in `deep_sort/LICENSE`.
