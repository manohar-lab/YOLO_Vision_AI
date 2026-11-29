# ⚡ YOLO Vision AI — Real-Time Object Detection & Tracking System

A complete, high-performance Computer Vision system powered by **Ultralytics YOLO11**, **PyTorch with CUDA acceleration**, and **Streamlit**. 

Engineered specifically for laptops with **NVIDIA GeForce RTX 3050 (4GB VRAM)** running Windows 11, with automatic fallback to CPU.

---

## 🚀 Key Features

1. **Hardware Acceleration & Telemetry**:
   - Automatic NVIDIA CUDA device binding (`cuda:0`).
   - Authentic, real-time GPU load, temperature, and VRAM monitoring via `nvidia-ml-py` / NVML.
   - Optimized for 4GB VRAM using YOLO11 Nano (`yolo11n.pt`) and default `imgsz=416`.

2. **Multi-Source Detection**:
   - **Live Webcam**: Low-latency video feed with real-time FPS overlay and bounding boxes.
   - **Image Detection**: Side-by-side original vs. annotated view with download buttons.
   - **Video Tracking**: Frame-by-frame processing with persistent object tracking.

3. **Persistent Object Tracking**:
   - ByteTrack / BoT-SORT tracker assigning unique, persistent IDs across frames.
   - Trajectory trail rendering to visualize movement paths.
   - Unique object counting across the entire session.

4. **Smart Analytics & SQLite Database**:
   - Automatic logging of detection sessions, bounding boxes, and confidence levels into `database/history.db`.
   - Real-time class frequency bar charts.
   - One-click CSV report export for individual sessions or entire histories.

5. **Modern Dark-Themed UI**:
   - Clean, professional Streamlit interface with dark cards and glowing accents.
   - Interactive threshold sliders, model selection, and class filtering.

---

## 📂 Project Structure

```text
YOLO_Vision_AI/
├── app.py                   # Streamlit web application dashboard
├── main.py                  # Standalone CLI & OpenCV pipeline
├── gpu_check.py             # Hardware verification & VRAM diagnostic tool
├── requirements.txt         # Pinned project dependencies
├── README.md                # Project documentation and run guide
├── models/
│   └── yolo11n.pt           # Pre-cached YOLO11 Nano model weights
├── modules/
│   ├── __init__.py
│   ├── detector.py          # YOLO detection engine
│   ├── tracker.py           # ByteTrack object tracking engine & trails
│   ├── analytics.py         # Real-time metrics & CSV report exporter
│   └── gpu_monitor.py       # PyTorch & NVML hardware telemetry monitor
├── database/
│   ├── __init__.py
│   ├── db_manager.py        # SQLite database manager
│   └── history.db           # Persistent SQLite database
└── outputs/
    ├── images/              # Exported annotated images
    ├── videos/              # Exported tracked videos
    └── reports/             # Exported CSV analytics reports
```

---

## 🛠️ Installation & Setup

### 1. Prerequisites
- **Python 3.11** installed.
- **NVIDIA Driver 572.40+** (supporting CUDA 12.x).

### 2. Install Dependencies
In your PowerShell terminal:
```bash
# 1. Install CUDA 12.4 PyTorch and Torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2. Install Project Dependencies
pip install -r requirements.txt
```

---

## ⚡ Quick Start

### 1. Verify GPU & CUDA Acceleration
Run the diagnostic script to ensure your RTX 3050 is recognized:
```bash
python gpu_check.py
```
*Expected output:* `CUDA Available: True`, `Active GPU: NVIDIA GeForce RTX 3050 ...`, and `[PASS] pynvml hardware telemetry is functional.`

---

### 2. Launch the Streamlit Dashboard (Recommended)
Launch the interactive dark-themed web dashboard:
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

**Dashboard Features:**
- **📹 Live Webcam Tab**: Select webcam index, toggle trails, and click **▶️ Start Camera**.
- **🖼️ Image Detection Tab**: Upload any `.jpg` or `.png` to view detections and download annotated results.
- **🎞️ Video Analysis Tab**: Upload `.mp4` videos to track moving objects and generate a downloadable processed video.
- **📊 History & Analytics Tab**: Inspect past detection sessions, view class breakdown charts, and export CSV reports.

---

### 3. Run Standalone CLI Pipeline

#### A. Live Webcam Stream with Tracking
```bash
# Run tracker on default camera (index 0) with HUD and CSV report
python main.py --source 0 --mode track --report
```

#### B. Image Detection
```bash
# Run detection on an image, save annotated output, and export CSV
python main.py --source outputs/images/bus.jpg --mode detect --save --report
```

#### C. Video File Tracking
```bash
# Track objects in a video file and save output
python main.py --source path/to/video.mp4 --mode track --save --report
```

#### CLI Options:
| Argument | Description | Default |
| :--- | :--- | :--- |
| `--source` | Camera index (`0`) or file path (`.jpg`, `.mp4`) | `0` |
| `--mode` | `track` (persistent IDs + trails) or `detect` | `track` |
| `--conf` | Confidence threshold (0.0 to 1.0) | `0.35` |
| `--imgsz` | Inference resolution (e.g. 320, 416, 640) | `416` |
| `--device` | Compute device (`cuda:0` or `cpu`) | `cuda:0` (auto) |
| `--save` | Save output files to `outputs/` | False |
| `--report` | Export session CSV report to `outputs/reports/` | False |
| `--no-view` | Run headlessly without popping an OpenCV window | False |

---

## 📊 Database Schema (`history.db`)

The SQLite database persists two relational tables:
1. **`sessions`**: Records session metadata (`session_id`, `start_time`, `end_time`, `source_type`, `model_name`, `device_used`, `total_detections`, `unique_objects`, `avg_fps`, `avg_confidence`).
2. **`detection_records`**: Records individual detected instances (`id`, `session_id`, `timestamp`, `class_name`, `confidence`, `track_id`, `bbox_x1`, `bbox_y1`, `bbox_x2`, `bbox_y2`).

---

## 🔧 Performance & Optimization Notes for RTX 3050 (4GB)

- **Input Resolution**: The system defaults to `imgsz=416`. This provides ~50–70 FPS with low VRAM footprint (<500 MB), preventing out-of-memory (OOM) errors.
- **Model Choice**: YOLO11 Nano (`yolo11n.pt`) is pre-loaded. It delivers high accuracy on 80 COCO classes while minimizing latency (~5–15 ms per frame).
- **Graceful CPU Fallback**: If CUDA is not detected, all modules automatically switch to CPU without throwing fatal exceptions.
