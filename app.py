"""
YOLO Vision AI — Minimalist Studio Dark Dashboard
Real-time object detection and tracking optimized for NVIDIA RTX 3050 (4GB VRAM).
Clean Linear/Apple-inspired dark slate interface with crisp typography and tabular telemetry.
"""

import os
import time
import tempfile
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from modules.gpu_monitor import GPUMonitor
from modules.detector import ObjectDetector
from modules.tracker import ObjectTracker
from modules.analytics import AnalyticsEngine
from database.db_manager import DatabaseManager


# Page Configuration
st.set_page_config(
    page_title="YOLO Vision AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Minimalist Studio Dark CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --bg-canvas: #09090b;
        --bg-surface: #111114;
        --bg-elevated: #18181b;
        --border-subtle: rgba(255, 255, 255, 0.08);
        --border-hover: rgba(255, 255, 255, 0.16);
        --text-primary: #fafafa;
        --text-secondary: #a1a1aa;
        --text-muted: #71717a;
        --accent-blue: #3b82f6;
        --accent-green: #22c55e;
        --accent-amber: #f59e0b;
    }

    html, body, .stApp {
        background-color: var(--bg-canvas);
        color: var(--text-primary);
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Clean Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #0c0c0f;
        border-right: 1px solid var(--border-subtle);
    }

    /* Reduce top clutter */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }

    /* Studio Header */
    .studio-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 18px 24px;
        background-color: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        margin-bottom: 24px;
    }
    .studio-title {
        font-size: 1.45rem;
        font-weight: 600;
        letter-spacing: -0.025em;
        color: var(--text-primary);
        margin: 0;
        line-height: 1.2;
    }
    .studio-meta {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-top: 6px;
        font-size: 0.82rem;
        color: var(--text-secondary);
    }
    .meta-pill {
        background-color: var(--bg-elevated);
        border: 1px solid var(--border-subtle);
        border-radius: 6px;
        padding: 2px 8px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        color: var(--text-secondary);
    }

    /* Subtle Status Pill */
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 5px 12px;
        border-radius: 9999px;
        font-size: 0.78rem;
        font-weight: 500;
        background-color: rgba(34, 197, 94, 0.08);
        border: 1px solid rgba(34, 197, 94, 0.25);
        color: #4ade80;
    }
    .status-pill-warn {
        background-color: rgba(245, 158, 11, 0.08);
        border: 1px solid rgba(245, 158, 11, 0.25);
        color: #fbbf24;
    }
    .status-indicator {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background-color: currentColor;
    }

    /* Minimalist Metric Card */
    .metric-card {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        padding: 14px 16px;
        transition: border-color 0.15s ease;
    }
    .metric-card:hover {
        border-color: var(--border-hover);
    }
    .metric-label {
        font-size: 0.75rem;
        font-weight: 500;
        color: var(--text-secondary);
        margin-bottom: 6px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .metric-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        display: inline-block;
    }
    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.55rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        color: var(--text-primary);
        line-height: 1.2;
    }
    .metric-unit {
        font-size: 0.8rem;
        font-weight: 400;
        color: var(--text-muted);
        margin-left: 3px;
    }
    .metric-sub {
        font-size: 0.72rem;
        color: var(--text-muted);
        margin-top: 4px;
    }

    /* Hardware Sidebar Card */
    .hw-card {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        padding: 14px;
        margin-bottom: 18px;
    }
    .hw-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 6px 0;
        font-size: 0.8rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.04);
    }
    .hw-row:last-child {
        border-bottom: none;
        padding-bottom: 0;
    }
    .hw-key {
        color: var(--text-secondary);
    }
    .hw-val {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        color: var(--text-primary);
        font-weight: 500;
    }
    .vram-track {
        width: 100%;
        height: 4px;
        background-color: rgba(255, 255, 255, 0.08);
        border-radius: 9999px;
        margin: 8px 0 4px 0;
        overflow: hidden;
    }
    .vram-fill {
        height: 100%;
        border-radius: 9999px;
        background-color: var(--accent-blue);
        transition: width 0.3s ease;
    }

    /* Standby Viewport Placeholder */
    .standby-box {
        background-color: var(--bg-surface);
        border: 1px dashed var(--border-hover);
        border-radius: 12px;
        padding: 64px 24px;
        text-align: center;
        color: var(--text-secondary);
    }
    .standby-title {
        font-size: 0.95rem;
        font-weight: 500;
        color: var(--text-primary);
        margin-bottom: 6px;
    }
    .standby-sub {
        font-size: 0.82rem;
        color: var(--text-muted);
    }

    /* Section Title */
    .section-heading {
        font-size: 0.95rem;
        font-weight: 600;
        color: var(--text-primary);
        letter-spacing: -0.01em;
        margin-bottom: 10px;
    }

    /* Clean Segmented Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background-color: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        padding: 4px;
        margin-bottom: 18px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border: none;
        border-radius: 7px;
        padding: 8px 16px;
        font-size: 0.85rem;
        font-weight: 500;
        color: var(--text-secondary);
        transition: all 0.15s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: var(--text-primary);
        background-color: rgba(255, 255, 255, 0.04);
    }
    .stTabs [aria-selected="true"] {
        background-color: var(--bg-elevated) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-subtle) !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Crisp Studio Buttons */
    .stButton > button {
        border-radius: 8px;
        font-size: 0.85rem;
        font-weight: 500;
        padding: 0.45rem 1rem;
        transition: all 0.15s ease;
    }
    .stButton > button[kind="primary"] {
        background-color: var(--text-primary) !important;
        color: #09090b !important;
        border: 1px solid var(--text-primary) !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #e4e4e7 !important;
        border-color: #e4e4e7 !important;
    }
    .stButton > button[kind="secondary"] {
        background-color: var(--bg-elevated) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-subtle) !important;
    }
    .stButton > button[kind="secondary"]:hover {
        border-color: var(--border-hover) !important;
        background-color: #27272a !important;
    }
</style>
""", unsafe_allow_html=True)


def render_metric_card(label: str, value: str, unit: str = "", subtitle: str = "", dot_color: str = "#3b82f6") -> str:
    """Returns clean HTML for a minimalist studio metric card."""
    unit_html = f'<span class="metric-unit">{unit}</span>' if unit else ""
    sub_html = f'<div class="metric-sub">{subtitle}</div>' if subtitle else ""
    return f"""
    <div class="metric-card">
        <div class="metric-label">
            <span>{label}</span>
            <span class="metric-dot" style="background-color: {dot_color};"></span>
        </div>
        <div class="metric-value">{value}{unit_html}</div>
        {sub_html}
    </div>
    """


def build_clean_bar_chart(class_counts: dict) -> px.bar:
    """Creates a clean minimalist horizontal bar chart for detected classes."""
    class_items = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)[:8]
    fig = px.bar(
        x=[v for _, v in class_items],
        y=[k for k, _ in class_items],
        orientation="h",
        labels={"x": "Count", "y": ""},
    )
    fig.update_traces(marker_color="#3b82f6", marker_line_width=0)
    fig.update_layout(
        title=dict(text="Detected Classes", font=dict(family="Inter", size=13, color="#fafafa"), x=0),
        paper_bgcolor="#111114",
        plot_bgcolor="#111114",
        font=dict(family="Inter", color="#a1a1aa", size=11),
        margin=dict(l=12, r=16, t=40, b=12),
        height=280,
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)", zeroline=False),
        yaxis=dict(showgrid=False, autorange="reversed"),
    )
    return fig


# Initialize Session State Singletons
@st.cache_resource
def get_database():
    return DatabaseManager()

@st.cache_resource
def get_gpu_monitor():
    return GPUMonitor()

@st.cache_resource
def load_detector_model(model_name: str, device: str, imgsz: int, conf: float, iou: float):
    return ObjectDetector(
        model_name=model_name,
        device=device,
        imgsz=imgsz,
        conf_thresh=conf,
        iou_thresh=iou,
    )

@st.cache_resource
def load_tracker_model(model_name: str, device: str, imgsz: int, conf: float, iou: float):
    return ObjectTracker(
        model_name=model_name,
        device=device,
        imgsz=imgsz,
        conf_thresh=conf,
        iou_thresh=iou,
    )

db = get_database()
gpu_mon = get_gpu_monitor()


# ==========================================
# SIDEBAR: HARDWARE & INFERENCE SETTINGS
# ==========================================
with st.sidebar:
    st.markdown('<div class="section-heading">Hardware</div>', unsafe_allow_html=True)

    telemetry = gpu_mon.get_telemetry()
    vram_pct = telemetry.get("vram_util_pct", 0.0)

    if telemetry["cuda_available"]:
        temp_str = f"{telemetry['temperature_c']}°C" if telemetry.get("temperature_c") is not None else "N/A"
        st.markdown(f"""
        <div class="hw-card">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                <span class="status-pill"><span class="status-indicator"></span>CUDA Active</span>
                <span style="font-size: 0.72rem; color: #71717a; font-family: 'JetBrains Mono', monospace;">GPU 0</span>
            </div>
            <div style="font-size: 0.85rem; font-weight: 600; color: #fafafa; margin-bottom: 8px;">
                {telemetry['gpu_name']}
            </div>
            <div class="hw-row">
                <span class="hw-key">VRAM</span>
                <span class="hw-val">{telemetry['vram_used_mb']:.0f} / {telemetry['vram_total_mb']:.0f} MB</span>
            </div>
            <div class="vram-track">
                <div class="vram-fill" style="width: {min(100.0, max(2.0, vram_pct))}%;"></div>
            </div>
            <div class="hw-row">
                <span class="hw-key">Utilization</span>
                <span class="hw-val">{telemetry['gpu_util_pct']}%</span>
            </div>
            <div class="hw-row">
                <span class="hw-key">Temperature</span>
                <span class="hw-val">{temp_str}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="hw-card">
            <div style="margin-bottom: 8px;">
                <span class="status-pill status-pill-warn"><span class="status-indicator"></span>CPU Fallback</span>
            </div>
            <div style="font-size: 0.78rem; color: #a1a1aa;">
                CUDA unavailable. Running inference on CPU.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-heading" style="margin-top: 8px;">Model & Inference</div>', unsafe_allow_html=True)

    device_option = st.selectbox(
        "Compute Device",
        options=["cuda:0", "cpu"] if telemetry["cuda_available"] else ["cpu"],
        index=0,
        help="Use CUDA for GPU acceleration or CPU fallback."
    )

    model_option = st.selectbox(
        "Model Weights",
        options=["yolo11n.pt", "yolo11s.pt"],
        index=0,
        help="YOLO11 Nano is optimized for 4GB VRAM real-time inference."
    )

    resolution_option = st.select_slider(
        "Input Size (imgsz)",
        options=[320, 416, 512, 640],
        value=416,
        help="416px offers optimal speed and low VRAM usage on RTX 3050."
    )

    conf_thresh = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=1.00,
        value=0.35,
        step=0.05,
        help="Minimum confidence required to keep a detection."
    )

    iou_thresh = st.slider(
        "IoU Threshold (NMS)",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
        help="Overlap threshold for Non-Maximum Suppression."
    )

    pipeline_mode = st.radio(
        "Pipeline Mode",
        options=["Object Tracking (IDs & Trails)", "Standard Detection"],
        index=0,
        help="Tracking assigns persistent IDs and draws motion trails."
    )

    temp_detector = load_detector_model(model_option, device_option, resolution_option, conf_thresh, iou_thresh)
    all_classes = list(temp_detector.names.values())
    selected_classes_names = st.multiselect(
        "Filter Classes",
        options=all_classes,
        default=[],
        placeholder="All 80 COCO classes",
        help="Leave empty to detect all classes."
    )
    selected_class_ids = (
        [k for k, v in temp_detector.names.items() if v in selected_classes_names]
        if selected_classes_names else None
    )


# ==========================================
# STUDIO HEADER
# ==========================================
active_status_html = (
    '<span class="status-pill"><span class="status-indicator"></span>GPU Ready</span>'
    if device_option.startswith("cuda")
    else '<span class="status-pill status-pill-warn"><span class="status-indicator"></span>CPU Mode</span>'
)

st.markdown(f"""
<div class="studio-header">
    <div>
        <h1 class="studio-title">YOLO Vision AI</h1>
        <div class="studio-meta">
            <span>Real-Time Detection &amp; Tracking Studio</span>
            <span class="meta-pill">{model_option}</span>
            <span class="meta-pill">{device_option}</span>
            <span class="meta-pill">{resolution_option}px</span>
        </div>
    </div>
    <div>
        {active_status_html}
    </div>
</div>
""", unsafe_allow_html=True)


# Main Navigation Tabs
tab_webcam, tab_image, tab_video, tab_history = st.tabs([
    "Live Webcam",
    "Image Detection",
    "Video Analysis",
    "History & Analytics"
])


# ==========================================
# TAB 1: LIVE WEBCAM
# ==========================================
with tab_webcam:
    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1.2, 1.3, 1, 1])
    with ctrl_col1:
        cam_index = st.number_input("Camera Index", min_value=0, max_value=4, value=0, step=1)
    with ctrl_col2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        draw_trails = st.checkbox("Show Motion Trails", value=True)
    with ctrl_col3:
        st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)
        start_button = st.button("Start Camera", key="cam_start", type="primary", use_container_width=True)
    with ctrl_col4:
        st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)
        stop_button = st.button("Stop Camera", key="cam_stop", use_container_width=True)

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # Studio KPI Grid
    m_fps, m_lat, m_cur, m_uniq, m_vram = st.columns(5)
    with m_fps:
        kpi_fps_box = st.empty()
        kpi_fps_box.markdown(render_metric_card("Frame Rate", "0.0", "FPS", "Live throughput", "#22c55e"), unsafe_allow_html=True)
    with m_lat:
        kpi_lat_box = st.empty()
        kpi_lat_box.markdown(render_metric_card("Inference", "0.0", "ms", "Model latency", "#3b82f6"), unsafe_allow_html=True)
    with m_cur:
        kpi_cur_box = st.empty()
        kpi_cur_box.markdown(render_metric_card("In Frame", "0", "", "Current detections", "#f59e0b"), unsafe_allow_html=True)
    with m_uniq:
        kpi_uniq_box = st.empty()
        kpi_uniq_box.markdown(render_metric_card("Unique Tracked", "0", "", "Distinct object IDs", "#a855f7"), unsafe_allow_html=True)
    with m_vram:
        kpi_vram_box = st.empty()
        kpi_vram_box.markdown(
            render_metric_card("VRAM Used", f"{telemetry['vram_used_mb']:.0f}", "MB", f"{telemetry['vram_util_pct']}% utilized", "#3b82f6"),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    stream_col, chart_col = st.columns([2.2, 1])
    with stream_col:
        video_placeholder = st.empty()
    with chart_col:
        chart_placeholder = st.empty()
        status_placeholder = st.empty()

    if "camera_running" not in st.session_state:
        st.session_state.camera_running = False

    if start_button:
        st.session_state.camera_running = True

    if stop_button:
        st.session_state.camera_running = False

    if not st.session_state.camera_running:
        video_placeholder.markdown("""
        <div class="standby-box">
            <div class="standby-title">Camera Standby</div>
            <div class="standby-sub">Click <b>Start Camera</b> above to begin real-time detection and tracking.</div>
        </div>
        """, unsafe_allow_html=True)

    if st.session_state.camera_running:
        cap = cv2.VideoCapture(int(cam_index))
        if not cap.isOpened():
            st.error(f"Could not access webcam at index {cam_index}. Check camera connection and permissions.")
            st.session_state.camera_running = False
        else:
            analytics = AnalyticsEngine(db)
            analytics.start_session(
                source_type="webcam",
                model_name=model_option,
                device=device_option,
            )

            if pipeline_mode.startswith("Object Tracking"):
                tracker = load_tracker_model(model_option, device_option, resolution_option, conf_thresh, iou_thresh)
                tracker.set_parameters(conf_thresh, iou_thresh, resolution_option)
                tracker.reset()
            else:
                detector = load_detector_model(model_option, device_option, resolution_option, conf_thresh, iou_thresh)
                detector.set_parameters(conf_thresh, iou_thresh, resolution_option)

            frame_i = 0
            unique_count = 0
            try:
                while st.session_state.camera_running:
                    ret, frame = cap.read()
                    if not ret:
                        st.warning("Camera stream ended or signal lost.")
                        break

                    frame_i += 1

                    if pipeline_mode.startswith("Object Tracking"):
                        annotated, detections, infer_ms, unique_count = tracker.track(
                            frame, classes=selected_class_ids, draw_trails=draw_trails
                        )
                    else:
                        annotated, detections, infer_ms = detector.detect(
                            frame, classes=selected_class_ids
                        )
                        unique_count = len(detections)

                    stats = analytics.update_frame(detections, infer_ms)
                    rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

                    if frame_i % 2 == 0:
                        kpi_fps_box.markdown(
                            render_metric_card("Frame Rate", f"{stats['fps']:.1f}", "FPS", "Live throughput", "#22c55e"),
                            unsafe_allow_html=True,
                        )
                        kpi_lat_box.markdown(
                            render_metric_card("Inference", f"{stats['inference_time_ms']:.1f}", "ms", "Model latency", "#3b82f6"),
                            unsafe_allow_html=True,
                        )
                        kpi_cur_box.markdown(
                            render_metric_card("In Frame", str(stats["current_frame_detections"]), "", "Current detections", "#f59e0b"),
                            unsafe_allow_html=True,
                        )
                        kpi_uniq_box.markdown(
                            render_metric_card("Unique Tracked", str(unique_count), "", "Distinct object IDs", "#a855f7"),
                            unsafe_allow_html=True,
                        )

                        if frame_i % 10 == 0:
                            live_tel = gpu_mon.get_telemetry()
                            kpi_vram_box.markdown(
                                render_metric_card("VRAM Used", f"{live_tel['vram_used_mb']:.0f}", "MB", f"{live_tel['vram_util_pct']}% utilized", "#3b82f6"),
                                unsafe_allow_html=True,
                            )

                        if stats["cumulative_classes"]:
                            fig = build_clean_bar_chart(stats["cumulative_classes"])
                            chart_placeholder.plotly_chart(fig, use_container_width=True)

                    time.sleep(0.005)

            except Exception as e:
                st.error(f"Stream error: {e}")
            finally:
                cap.release()
                summary = analytics.end_session(unique_objects_count=unique_count)
                status_placeholder.success(
                    f"Session saved · {summary.get('total_detections', 0)} detections logged."
                )

                csv_path = analytics.generate_csv_report()
                if os.path.exists(csv_path):
                    with open(csv_path, "rb") as f:
                        st.download_button(
                            label="Download Session CSV",
                            data=f.read(),
                            file_name=os.path.basename(csv_path),
                            mime="text/csv",
                            use_container_width=True,
                        )


# ==========================================
# TAB 2: IMAGE DETECTION
# ==========================================
with tab_image:
    st.markdown('<div class="section-heading">Image Object Detection</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload an image file",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Supports JPG, PNG, BMP, and WEBP."
    )

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image_bgr is None:
            st.error("Unable to decode image. Please upload a valid image file.")
        else:
            detector = load_detector_model(model_option, device_option, resolution_option, conf_thresh, iou_thresh)
            detector.set_parameters(conf_thresh, iou_thresh, resolution_option)

            analytics = AnalyticsEngine(db)
            analytics.start_session("image", model_option, detector.device)

            with st.spinner("Running inference..."):
                annotated_bgr, detections, infer_ms = detector.detect(
                    image_bgr, classes=selected_class_ids
                )
                stats = analytics.update_frame(detections, infer_ms)
                analytics.end_session(unique_objects_count=len(detections))

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.markdown(render_metric_card("Objects Detected", str(len(detections)), "", "Total instances", "#3b82f6"), unsafe_allow_html=True)
            with k2:
                st.markdown(render_metric_card("Inference Time", f"{infer_ms:.1f}", "ms", f"Device: {detector.device}", "#22c55e"), unsafe_allow_html=True)
            with k3:
                st.markdown(render_metric_card("Avg Confidence", f"{stats['avg_confidence_pct']:.1f}", "%", "Mean detection score", "#a855f7"), unsafe_allow_html=True)
            with k4:
                st.markdown(render_metric_card("Resolution", f"{image_bgr.shape[1]}×{image_bgr.shape[0]}", "", "Original dimensions", "#f59e0b"), unsafe_allow_html=True)

            st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

            col_orig, col_annot = st.columns(2)
            with col_orig:
                st.caption("Original")
                st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
            with col_annot:
                st.caption("Detections")
                st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

            if detections:
                st.markdown('<div class="section-heading" style="margin-top: 12px;">Detection Details</div>', unsafe_allow_html=True)
                dets_df = pd.DataFrame([
                    {
                        "Class": d["class_name"],
                        "Confidence": f"{d['confidence'] * 100:.1f}%",
                        "Bounding Box [x1, y1, x2, y2]": f"[{d['bbox'][0]:.1f}, {d['bbox'][1]:.1f}, {d['bbox'][2]:.1f}, {d['bbox'][3]:.1f}]"
                    }
                    for d in detections
                ])
                st.dataframe(dets_df, use_container_width=True, hide_index=True)

            col_act1, col_act2 = st.columns(2)
            with col_act1:
                is_success, buffer = cv2.imencode(".jpg", annotated_bgr)
                if is_success:
                    st.download_button(
                        label="Download Annotated Image",
                        data=buffer.tobytes(),
                        file_name=f"detected_{uploaded_file.name}",
                        mime="image/jpeg",
                        use_container_width=True,
                    )
            with col_act2:
                csv_path = analytics.generate_csv_report()
                if os.path.exists(csv_path):
                    with open(csv_path, "rb") as f:
                        st.download_button(
                            label="Download CSV Report",
                            data=f.read(),
                            file_name=f"report_{uploaded_file.name}.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )


# ==========================================
# TAB 3: VIDEO ANALYSIS
# ==========================================
with tab_video:
    st.markdown('<div class="section-heading">Video Detection &amp; Tracking</div>', unsafe_allow_html=True)

    uploaded_video = st.file_uploader(
        "Upload a video file",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        help="Supports MP4, AVI, MOV, MKV, and WEBM."
    )

    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_video.name)[1])
        tfile.write(uploaded_video.read())
        tfile.flush()
        tfile.close()

        cap = cv2.VideoCapture(tfile.name)
        if not cap.isOpened():
            st.error("Unable to open the uploaded video file.")
            cap.release()
            os.unlink(tfile.name)
        else:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            st.markdown(f"""
            <div class="hw-card" style="margin: 10px 0 14px 0;">
                <div style="display: flex; gap: 24px; flex-wrap: wrap; font-size: 0.82rem;">
                    <span><span class="hw-key">File:</span> <span class="hw-val">{uploaded_video.name}</span></span>
                    <span><span class="hw-key">Frames:</span> <span class="hw-val">{total_frames}</span></span>
                    <span><span class="hw-key">Resolution:</span> <span class="hw-val">{width}×{height}</span></span>
                    <span><span class="hw-key">FPS:</span> <span class="hw-val">{video_fps:.1f}</span></span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if st.button("Process Video", type="primary", use_container_width=True):
                progress_bar = st.progress(0.0)
                status_text = st.empty()
                video_view = st.empty()

                analytics = AnalyticsEngine(db)
                analytics.start_session("video", model_option, device_option)

                if pipeline_mode.startswith("Object Tracking"):
                    engine = load_tracker_model(model_option, device_option, resolution_option, conf_thresh, iou_thresh)
                    engine.set_parameters(conf_thresh, iou_thresh, resolution_option)
                    engine.reset()
                else:
                    engine = load_detector_model(model_option, device_option, resolution_option, conf_thresh, iou_thresh)
                    engine.set_parameters(conf_thresh, iou_thresh, resolution_option)

                out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "videos")
                os.makedirs(out_dir, exist_ok=True)
                out_video_path = os.path.join(out_dir, f"processed_{uploaded_video.name}.mp4")
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out_writer = cv2.VideoWriter(out_video_path, fourcc, video_fps, (width, height))

                processed_count = 0
                unique_count = 0
                start_t = time.time()

                try:
                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break

                        processed_count += 1

                        if pipeline_mode.startswith("Object Tracking"):
                            annotated, detections, infer_ms, unique_count = engine.track(
                                frame, classes=selected_class_ids, draw_trails=True
                            )
                        else:
                            annotated, detections, infer_ms = engine.detect(
                                frame, classes=selected_class_ids
                            )
                            unique_count = len(detections)

                        out_writer.write(annotated)
                        stats = analytics.update_frame(detections, infer_ms)

                        if processed_count % 5 == 0 or processed_count == total_frames:
                            pct = processed_count / max(1, total_frames)
                            progress_bar.progress(min(1.0, pct))
                            status_text.caption(
                                f"Frame {processed_count}/{total_frames} ({pct * 100:.0f}%) · "
                                f"Latency: {infer_ms:.1f} ms · FPS: {stats['fps']:.1f} · Unique IDs: {unique_count}"
                            )
                            video_view.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
                finally:
                    cap.release()
                    out_writer.release()
                    if os.path.exists(tfile.name):
                        os.unlink(tfile.name)

                total_duration = time.time() - start_t
                summary = analytics.end_session(unique_objects_count=unique_count)
                st.success(
                    f"Completed in {total_duration:.1f}s · "
                    f"Total Detections: {summary['total_detections']} · Unique Objects: {summary['unique_objects']}"
                )

                col_v1, col_v2 = st.columns(2)
                with col_v1:
                    if os.path.exists(out_video_path):
                        with open(out_video_path, "rb") as vf:
                            st.download_button(
                                label="Download Processed Video",
                                data=vf.read(),
                                file_name=f"processed_{uploaded_video.name}",
                                mime="video/mp4",
                                use_container_width=True,
                            )
                with col_v2:
                    csv_path = analytics.generate_csv_report()
                    if os.path.exists(csv_path):
                        with open(csv_path, "rb") as f:
                            st.download_button(
                                label="Download CSV Report",
                                data=f.read(),
                                file_name=f"report_{uploaded_video.name}.csv",
                                mime="text/csv",
                                use_container_width=True,
                            )
            else:
                cap.release()
                if os.path.exists(tfile.name):
                    os.unlink(tfile.name)


# ==========================================
# TAB 4: HISTORY & ANALYTICS
# ==========================================
with tab_history:
    st.markdown('<div class="section-heading">Session History &amp; Analytics</div>', unsafe_allow_html=True)

    col_h_act1, col_h_act2, _ = st.columns([1, 1, 3])
    with col_h_act1:
        if st.button("Refresh", use_container_width=True):
            st.rerun()
    with col_h_act2:
        if st.button("Clear History", use_container_width=True):
            db.clear_all_history()
            st.success("History cleared.")
            st.rerun()

    sessions_df = db.get_recent_sessions(limit=50)

    if sessions_df.empty:
        st.info("No detection sessions recorded yet. Run a webcam, image, or video session to view analytics.")
    else:
        st.caption("Recent Sessions")
        st.dataframe(sessions_df, use_container_width=True, hide_index=True)

        dist_df = db.get_class_distribution()
        if not dist_df.empty:
            st.markdown('<div class="section-heading" style="margin-top: 14px;">Class Distribution</div>', unsafe_allow_html=True)
            c_dist1, c_dist2 = st.columns([1, 1])
            with c_dist1:
                st.dataframe(dist_df, use_container_width=True, hide_index=True)
            with c_dist2:
                fig_dist = px.pie(
                    dist_df,
                    names="class_name",
                    values="count",
                    hole=0.55,
                    color_discrete_sequence=["#3b82f6", "#22c55e", "#a855f7", "#f59e0b", "#64748b"],
                )
                fig_dist.update_layout(
                    paper_bgcolor="#111114",
                    font=dict(family="Inter", color="#a1a1aa", size=11),
                    margin=dict(l=10, r=10, t=10, b=10),
                    height=280,
                )
                st.plotly_chart(fig_dist, use_container_width=True)

        session_ids = sessions_df["session_id"].tolist()
        chosen_session = st.selectbox("Inspect Session", options=session_ids)
        if chosen_session:
            records_df = db.get_session_records(chosen_session)
            st.caption(f"{chosen_session} · {len(records_df)} detections")
            st.dataframe(records_df, use_container_width=True, hide_index=True)

            reports_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "reports")
            os.makedirs(reports_dir, exist_ok=True)
            csv_target = os.path.join(reports_dir, f"{chosen_session}_export.csv")
            db.export_session_to_csv(chosen_session, csv_target)
            if os.path.exists(csv_target):
                with open(csv_target, "rb") as f:
                    st.download_button(
                        label=f"Download CSV ({chosen_session})",
                        data=f.read(),
                        file_name=f"{chosen_session}_export.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
