# ⚡ YOLO Vision AI
### Real-Time Object Detection, Tracking & GPU Analytics System

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![YOLO](https://img.shields.io/badge/YOLO11-Ultralytics-purple)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20Accelerated-orange?logo=pytorch)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv)
![SQLite](https://img.shields.io/badge/Database-SQLite-blue?logo=sqlite)
![License](https://img.shields.io/badge/License-MIT-green)

**YOLO Vision AI** is a real-time computer vision application powered by Ultralytics YOLO11, PyTorch, CUDA, OpenCV, and Streamlit. It detects, tracks, and analyzes objects from live webcam feeds, images, and video files while providing GPU performance monitoring and historical analytics.

The system is optimized for Windows 11 laptops equipped with NVIDIA GPUs, particularly the **GeForce RTX 3050 (4GB VRAM)**, with automatic CPU fallback when CUDA is unavailable.

---

## 🚀 Features

### 1. Real-Time Object Detection
- Powered by Ultralytics YOLO11 Nano (`yolo11n.pt`).
- Detects multiple objects in images and video streams.
- Displays bounding boxes, object labels, and confidence scores.
- Adjustable confidence threshold.
- Custom class filtering.

### 2. GPU Acceleration & Monitoring
- Automatic CUDA device detection.
- NVIDIA GPU utilization monitoring.
- Real-time GPU temperature monitoring.
- VRAM usage and availability tracking.
- Automatic CPU fallback.
- Optimized inference settings for 4GB VRAM GPUs.

### 3. Multi-Source Processing

| Input Source | Capabilities |
|---|---|
| Webcam | Live object detection and FPS monitoring |
| Images | Object detection and annotated image export |
| Videos | Frame-by-frame object detection and tracking |

### 4. Object Tracking
- Persistent object identification.
- ByteTrack tracking algorithm.
- BoT-SORT support.
- Unique tracking IDs.
- Object movement trajectory trails.
- Unique object counting.

### 5. Analytics & Reporting
- Real-time object counting.
- Object class frequency charts.
- Detection confidence analysis.
- Average FPS monitoring.
- Session history tracking.
- CSV report generation.
- SQLite-based persistent storage.

### 6. Interactive Dashboard
- Modern dark-themed Streamlit interface.
- Live webcam monitoring.
- Image and video upload support.
- Adjustable detection parameters.
- GPU telemetry dashboard.
- Historical analytics visualization.
- Downloadable detection reports.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Core programming language |
| Ultralytics YOLO11 | Object detection |
| PyTorch | Deep learning framework |
| CUDA 12.4 | GPU acceleration |
| OpenCV | Image and video processing |
| Streamlit | Interactive dashboard |
| ByteTrack | Object tracking |
| BoT-SORT | Alternative tracking algorithm |
| SQLite | Detection history storage |
| Pandas | Data processing |
| Plotly | Interactive analytics |
| NVIDIA NVML | GPU telemetry |

---

## 💻 Hardware Requirements

### Recommended Configuration

| Component | Specification |
|---|---|
| Operating System | Windows 11 |
| Processor | Intel Core i5 or equivalent |
| GPU | NVIDIA GeForce RTX 3050 |
| GPU Memory | 4GB VRAM |
| RAM | 16GB |
| Python | 3.11 |
| NVIDIA Driver | Compatible with CUDA 12.4 |

### Model Configuration

| Parameter | Default |
|---|---|
| Model | YOLO11 Nano |
| Model File | `yolo11n.pt` |
| Input Resolution | 416 × 416 |
| Confidence Threshold | 0.35 |
| Device | CUDA:0 (when available) |
| Tracking | ByteTrack |

---

## 📂 Project Structure

```text
YOLO_Vision_AI/
│
├── app.py
├── main.py
├── gpu_check.py
├── requirements.txt
├── README.md
│
├── models/
│   └── yolo11n.pt
│
├── modules/
│   ├── __init__.py
│   ├── detector.py
│   ├── tracker.py
│   ├── analytics.py
│   └── gpu_monitor.py
│
├── database/
│   ├── __init__.py
│   ├── db_manager.py
│   └── history.db
│
└── outputs/
    ├── images/
    ├── videos/
    └── reports/
```

---

## ⚙️ Installation & Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOLO_Vision_AI.git

cd YOLO_Vision_AI
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv

venv\Scripts\activate
```

### Step 3: Upgrade pip

```bash
python -m pip install --upgrade pip
```

### Step 4: Install PyTorch with CUDA Support

For NVIDIA CUDA 12.4-compatible PyTorch wheels:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### Step 5: Install Project Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Verify GPU Availability

```bash
python gpu_check.py
```

Expected diagnostic output:

```text
CUDA Available: True
Active GPU: NVIDIA GeForce RTX 3050
GPU Memory: 4GB

[PASS] CUDA acceleration is available.
[PASS] NVIDIA GPU telemetry is functional.
```

*Actual results depend on your installed hardware, drivers, and software environment.*

---

## ▶️ Running the Application

### Option 1: Launch Streamlit Dashboard

```bash
streamlit run app.py
```

Open your browser:

```text
http://localhost:8501
```

### Option 2: Run Object Detection from Webcam

```bash
python main.py --source 0 --mode detect
```

### Option 3: Run Webcam with Object Tracking

```bash
python main.py --source 0 --mode track --report
```

### Option 4: Detect Objects in an Image

```bash
python main.py --source path/to/image.jpg --mode detect --save --report
```

### Option 5: Track Objects in a Video

```bash
python main.py --source path/to/video.mp4 --mode track --save --report
```

---

## 🎛️ CLI Configuration

| Argument | Description | Default |
|---|---|---|
| `--source` | Webcam index or media file path | `0` |
| `--mode` | Detection or tracking | `track` |
| `--conf` | Detection confidence threshold | `0.35` |
| `--imgsz` | Input image resolution | `416` |
| `--device` | CUDA or CPU | Auto |
| `--save` | Save processed output | Disabled |
| `--report` | Generate CSV report | Disabled |
| `--no-view` | Disable OpenCV display window | Disabled |

Example:

```bash
python main.py --source 0 --mode track --conf 0.4 --imgsz 416 --save --report
```

---

## 🗄️ Database Architecture

YOLO Vision AI uses SQLite to maintain historical detection records.

### Sessions Table

Stores information about each detection session.

| Column | Description |
|---|---|
| session_id | Unique session identifier |
| start_time | Session start timestamp |
| end_time | Session end timestamp |
| source_type | Webcam, image, or video |
| model_name | YOLO model used |
| device_used | CUDA or CPU |
| total_detections | Total detection instances |
| unique_objects | Unique tracked objects |
| avg_fps | Average processing FPS |
| avg_confidence | Average detection confidence |

### Detection Records Table

Stores individual object detection information.

| Column | Description |
|---|---|
| id | Record identifier |
| session_id | Associated session |
| timestamp | Detection timestamp |
| class_name | Detected object class |
| confidence | Detection confidence |
| track_id | Persistent tracking ID |
| bbox_x1 | Bounding box left |
| bbox_y1 | Bounding box top |
| bbox_x2 | Bounding box right |
| bbox_y2 | Bounding box bottom |

---

## ⚡ Performance Optimization

The application is configured to run efficiently on NVIDIA RTX 3050 4GB GPUs.

Recommended configurations:

| Parameter | Recommended Starting Value |
|---|---|
| YOLO Model | YOLO11 Nano |
| Image Size | 416 |
| Batch Size | 1 |
| Precision | FP32 initially; FP16 if supported |
| GPU Device | CUDA:0 |
| Video Processing | Frame-by-frame |

Performance depends on video resolution, object count, GPU utilization, tracking overhead, and other running applications.

---

## 🔮 Future Enhancements

- [ ] Custom YOLO model training.
- [ ] Object detection using uploaded custom datasets.
- [ ] Real-time multi-camera monitoring.
- [ ] Object counting and zone-based detection.
- [ ] Vehicle number plate recognition.
- [ ] Face detection and anonymization.
- [ ] Advanced object movement analytics.
- [ ] Detection alerts and notifications.
- [ ] ONNX and TensorRT optimization.
- [ ] Export analytics as PDF reports.
- [ ] Docker deployment support.
- [ ] Cloud-based monitoring dashboard.

---

## 📊 Applications

YOLO Vision AI can be extended for:

- Smart surveillance systems.
- Traffic monitoring.
- Industrial quality inspection.
- Retail customer analytics.
- Vehicle detection and counting.
- Smart parking systems.
- Workplace safety monitoring.
- Real-time computer vision research.

---

## 🤝 Contributing

Contributions, feature requests, and suggestions are welcome.

1. Fork this repository.
2. Create a feature branch.
3. Implement your changes.
4. Commit your changes.
5. Open a Pull Request.

---

## 👨‍💻 Author

**Manohar R.**

Artificial Intelligence & Data Science  
Interested in Computer Vision, Deep Learning, Machine Learning, and AI-powered applications.

---

## 📜 License

This project is licensed under the MIT License.

---

**Built with Python, YOLO11, PyTorch, CUDA, and OpenCV.**

*Turning real-time visual data into intelligent insights.* ⚡
