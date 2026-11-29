"""
YOLO Vision AI - Modern Cyber-Dark Streamlit Dashboard
High-performance real-time object detection & tracking optimized for NVIDIA RTX 3050 (4GB VRAM).
Sleek Cyber-Dark Theme, Glassmorphism, Glowing HUD Indicators, and Plotly Visualizations.
"""

import os
import time
import tempfile
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image

from modules.gpu_monitor import GPUMonitor
from modules.detector import ObjectDetector
from modules.tracker import ObjectTracker
from modules.analytics import AnalyticsEngine
from database.db_manager import DatabaseManager

# Page Configuration
st.set_page_config(
    page_title="YOLO Vision AI // RTX 3050",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Cyber-Dark Theme & Glassmorphic HUD Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;700&family=Rajdhani:wght@500;600;700&display=swap');

    /* Global Reset & Futuristic Dark Palette */
    :root {
        --bg-main: #06090e;
        --bg-card: rgba(13, 20, 36, 0.75);
        --bg-card-hover: rgba(20, 31, 56, 0.85);
        --border-glass: rgba(56, 189, 248, 0.18);
        --border-glass-glow: rgba(56, 189, 248, 0.45);
        --accent-cyan: #00f2fe;
        --accent-emerald: #10b981;
        --accent-purple: #a855f7;
        --accent-amber: #f59e0b;
        --text-primary: #f8fafc;
        --text-muted: #94a3b8;
    }

    .stApp {
        background: radial-gradient(circle at 15% 15%, #0d1527 0%, #06090e 65%, #03060a 100%);
        color: var(--text-primary);
        font-family: 'Inter', sans-serif;
    }

    /* Top Cyber Header Banner */
    .cyber-header {
        position: relative;
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.9) 0%, rgba(30, 41, 59, 0.8) 100%);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid var(--border-glass);
        border-radius: 16px;
        padding: 22px 28px;
        margin-bottom: 24px;
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.7), inset 0 1px 0 rgba(255, 255, 255, 0.08);
        display: flex;
        align-items: center;
        justify-content: space-between;
        overflow: hidden;
    }
    .cyber-header::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0; height: 2px;
        background: linear-gradient(90deg, #00f2fe 0%, #4facfe 50%, #10b981 100%);
    }
    .cyber-header-title {
        font-family: 'Rajdhani', sans-serif;
        font-size: 2.1rem;
        font-weight: 700;
        letter-spacing: 1.5px;
        margin: 0;
        background: linear-gradient(90deg, #38bdf8 0%, #00f2fe 50%, #34d399 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 0 30px rgba(56, 189, 248, 0.25);
    }
    .cyber-header-subtitle {
        color: var(--text-muted);
        font-size: 0.92rem;
        margin-top: 4px;
        font-family: 'Inter', sans-serif;
        display: flex;
        gap: 12px;
        align-items: center;
    }

    /* Live Pulsing Beacon */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .status-active {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.4);
        color: #34d399;
        box-shadow: 0 0 15px rgba(16, 185, 129, 0.2);
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #10b981;
        box-shadow: 0 0 10px #10b981;
        animation: pulse-glow 2s infinite ease-in-out;
    }
    @keyframes pulse-glow {
        0%, 100% { opacity: 1; transform: scale(1); box-shadow: 0 0 10px #10b981; }
        50% { opacity: 0.4; transform: scale(0.85); box-shadow: 0 0 4px #10b981; }
    }

    /* Cyber Glass KPI Cards */
    .kpi-card {
        background: var(--bg-card);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid var(--border-glass);
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.4);
        transition: all 0.3s cubic-bezier(0.16, 1, 0.3, 1);
        position: relative;
        overflow: hidden;
    }
    .kpi-card:hover {
        border-color: var(--border-glass-glow);
        transform: translateY(-2px);
        box-shadow: 0 12px 28px rgba(0, 242, 254, 0.15);
    }
    .kpi-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        color: var(--text-muted);
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.85rem;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.5px;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: var(--text-muted);
        margin-top: 4px;
    }

    /* Sidebar Hardware Panel */
    .sidebar-panel {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid var(--border-glass);
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 20px;
        backdrop-filter: blur(10px);
    }
    .telemetry-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 6px 0;
        font-size: 0.85rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    }
    .telemetry-row:last-child {
        border-bottom: none;
    }
    .telemetry-val {
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
        color: var(--accent-cyan);
    }

    /* Progress bar in sidebar */
    .vram-bar-bg {
        width: 100%;
        height: 6px;
        background: rgba(255, 255, 255, 0.08);
        border-radius: 3px;
        margin-top: 8px;
        overflow: hidden;
    }
    .vram-bar-fill {
        height: 100%;
        border-radius: 3px;
        background: linear-gradient(90deg, #10b981 0%, #00f2fe 70%, #f59e0b 100%);
        transition: width 0.4s ease;
    }

    /* Viewport Frame with Reticle Corners */
    .viewport-container {
        position: relative;
        border: 1px solid var(--border-glass);
        border-radius: 14px;
        overflow: hidden;
        background: #020408;
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.6);
    }

    /* Streamlit Tabs Customization */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: transparent;
        border-bottom: 1px solid var(--border-glass);
        padding-bottom: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        background: rgba(15, 23, 42, 0.4);
        border: 1px solid rgba(56, 189, 248, 0.12);
        border-radius: 8px 8px 0 0;
        padding: 10px 22px;
        font-family: 'Rajdhani', sans-serif;
        font-size: 1.05rem;
        font-weight: 600;
        letter-spacing: 0.8px;
        color: var(--text-muted);
        transition: all 0.2s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: var(--text-primary);
        border-color: rgba(56, 189, 248, 0.35);
        background: rgba(15, 23, 42, 0.8);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(180deg, rgba(56, 189, 248, 0.15) 0%, rgba(15, 23, 42, 0.9) 100%) !important;
        border-color: var(--accent-cyan) !important;
        color: #00f2fe !important;
        box-shadow: 0 4px 15px rgba(0, 242, 254, 0.2);
    }

    /* Primary Gradient Buttons */
    .stButton>button {
        border-radius: 8px;
        font-family: 'Inter', sans-serif;
        font-weight: 600;
        letter-spacing: 0.5px;
        transition: all 0.25s ease;
        border: 1px solid transparent;
    }
    .stButton>button[kind="primary"] {
        background: linear-gradient(135deg, #0284c7 0%, #00f2fe 100%) !important;
        color: #04101e !important;
        font-weight: 700;
        box-shadow: 0 0 20px rgba(0, 242, 254, 0.35);
        border: none !important;
    }
    .stButton>button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 0 30px rgba(0, 242, 254, 0.6);
    }
    .stButton>button[kind="secondary"] {
        background: rgba(30, 41, 59, 0.6) !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        color: var(--text-primary) !important;
    }
    .stButton>button[kind="secondary"]:hover {
        border-color: rgba(255, 255, 255, 0.3) !important;
        background: rgba(30, 41, 59, 0.9) !important;
    }
</style>
""", unsafe_allow_html=True)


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
# SIDEBAR: HARDWARE & INFERENCE CONTROLS
# ==========================================
with st.sidebar:
    st.markdown("""
        <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 12px;">
            <span style="font-size: 1.4rem;">⚡</span>
            <span style="font-family: 'Rajdhani', sans-serif; font-size: 1.3rem; font-weight: 700; letter-spacing: 1px; color: #38bdf8;">
                TELEMETRY ENGINE
            </span>
        </div>
    """, unsafe_allow_html=True)

    telemetry = gpu_mon.get_telemetry()
    vram_pct = telemetry.get("vram_util_pct", 0.0)

    if telemetry["cuda_available"]:
        st.markdown(f"""
        <div class="sidebar-panel">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                <span class="status-badge status-active">
                    <span class="status-dot"></span> NVIDIA CUDA
                </span>
                <span style="font-size: 0.75rem; color: #94a3b8; font-family: 'JetBrains Mono', monospace;">ID: 0</span>
            </div>
            <div style="font-weight: 600; font-size: 0.95rem; color: #f8fafc; margin-bottom: 10px;">
                {telemetry['gpu_name']}
            </div>
            <div class="telemetry-row">
                <span style="color: #94a3b8;">VRAM Allocated</span>
                <span class="telemetry-val">{telemetry['vram_used_mb']:.0f} / {telemetry['vram_total_mb']:.0f} MB</span>
            </div>
            <div class="vram-bar-bg">
                <div class="vram-bar-fill" style="width: {min(100.0, max(2.0, vram_pct))}%;"></div>
            </div>
            <div class="telemetry-row" style="margin-top: 8px;">
                <span style="color: #94a3b8;">GPU Core Load</span>
                <span class="telemetry-val">{telemetry['gpu_util_pct']}%</span>
            </div>
            <div class="telemetry-row">
                <span style="color: #94a3b8;">Thermal Junction</span>
                <span class="telemetry-val">{telemetry['temperature_c']}°C</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="sidebar-panel" style="border-color: rgba(245, 158, 11, 0.4);">
            <div style="color: #f59e0b; font-weight: 600; font-size: 0.9rem; margin-bottom: 6px;">
                ⚠️ CPU Mode Active
            </div>
            <div style="font-size: 0.8rem; color: #94a3b8;">
                CUDA GPU not detected. Inference running on host CPU cores.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
        <div style="display: flex; align-items: center; gap: 8px; margin: 20px 0 10px 0;">
            <span style="font-size: 1.2rem;">⚙️</span>
            <span style="font-family: 'Rajdhani', sans-serif; font-size: 1.15rem; font-weight: 700; letter-spacing: 0.8px; color: #e2e8f0;">
                INFERENCE SETTINGS
            </span>
        </div>
    """, unsafe_allow_html=True)

    device_option = st.selectbox(
        "Compute Hardware",
        options=["cuda:0", "cpu"] if telemetry["cuda_available"] else ["cpu"],
        index=0,
        help="Select NVIDIA RTX 3050 CUDA acceleration or CPU fallback."
    )

    model_option = st.selectbox(
        "Model Checkpoint",
        options=["yolo11n.pt", "yolo11s.pt"],
        index=0,
        help="YOLO11 Nano is tuned for maximum throughput on 4GB VRAM."
    )

    resolution_option = st.select_slider(
        "Inference Resolution (imgsz)",
        options=[320, 416, 512, 640],
        value=416,
        help="416 provides optimal real-time throughput (>50 FPS) on RTX 3050."
    )

    conf_thresh = st.slider(
        "Confidence Gate",
        min_value=0.10,
        max_value=1.00,
        value=0.35,
        step=0.05,
        help="Minimum confidence threshold required to register a detection."
    )

    iou_thresh = st.slider(
        "NMS IoU Gate",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
        help="Non-Maximum Suppression threshold."
    )

    pipeline_mode = st.radio(
        "Pipeline Mode",
        options=["Object Tracking (IDs & Trails)", "Standard Detection"],
        index=0,
        help="Tracking preserves persistent object IDs and draws trajectory trails."
    )

    # Class filter options
    temp_detector = load_detector_model(model_option, device_option, resolution_option, conf_thresh, iou_thresh)
    all_classes = list(temp_detector.names.values())
    selected_classes_names = st.multiselect(
        "Class Filter (Optional)",
        options=all_classes,
        default=[],
        help="Select classes to detect. Empty detects all 80 classes."
    )
    selected_class_ids = (
        [k for k, v in temp_detector.names.items() if v in selected_classes_names]
        if selected_classes_names else None
    )


# ==========================================
# HEADER BANNER
# ==========================================
st.markdown(f"""
<div class="cyber-header">
    <div>
        <div class="cyber-header-title">⚡ YOLO VISION AI // RTX 3050</div>
        <div class="cyber-header-subtitle">
            <span>CORE: <b style="color: #38bdf8;">YOLO11 NANO</b></span>
            <span>•</span>
            <span>BACKEND: <b style="color: #34d399;">PYTORCH CUDA 12.4</b></span>
            <span>•</span>
            <span>PRECISION: <b style="color: #a855f7;">FP16 / TENSORRT READY</b></span>
        </div>
    </div>
    <div>
        <div class="status-badge status-active">
            <span class="status-dot"></span> SYSTEM ONLINE
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# Main Tabs Navigation
tab_webcam, tab_image, tab_video, tab_history = st.tabs([
    "📹 LIVE WEBCAM HUD",
    "🖼️ IMAGE DETECTION",
    "🎞️ VIDEO ANALYSIS",
    "📊 TELEMETRY & DATABASE"
])


# ==========================================
# TAB 1: LIVE WEBCAM HUD
# ==========================================
with tab_webcam:
    col_c1, col_c2, col_c3 = st.columns([1, 1, 2])
    with col_c1:
        cam_index = st.number_input("Camera Index", min_value=0, max_value=4, value=0, step=1)
    with col_c2:
        draw_trails = st.checkbox("Trajectory Trails", value=True)

    btn_start_col, btn_stop_col, _ = st.columns([1, 1, 3])
    with btn_start_col:
        start_button = st.button("▶️ ENGAGE STREAM", key="cam_start", type="primary", use_container_width=True)
    with btn_stop_col:
        stop_button = st.button("⏹️ DISENGAGE", key="cam_stop", use_container_width=True)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # High-Tech Cyber KPI Grid Placeholders
    m_fps, m_lat, m_cur, m_uniq, m_vram = st.columns(5)
    with m_fps:
        kpi_fps_box = st.empty()
        kpi_fps_box.markdown("""
        <div class="kpi-card">
            <div class="kpi-label"><span>Throughput</span><span style="color:#00f2fe;">⚡</span></div>
            <div class="kpi-value" style="color: #00f2fe;">0.0 <span style="font-size: 0.9rem; color: #94a3b8;">FPS</span></div>
            <div class="kpi-sub">Real-Time Framerate</div>
        </div>
        """, unsafe_allow_html=True)
    with m_lat:
        kpi_lat_box = st.empty()
        kpi_lat_box.markdown("""
        <div class="kpi-card">
            <div class="kpi-label"><span>Latency</span><span style="color:#10b981;">⏱️</span></div>
            <div class="kpi-value" style="color: #10b981;">0.0 <span style="font-size: 0.9rem; color: #94a3b8;">ms</span></div>
            <div class="kpi-sub">Pure Model Pass</div>
        </div>
        """, unsafe_allow_html=True)
    with m_cur:
        kpi_cur_box = st.empty()
        kpi_cur_box.markdown("""
        <div class="kpi-card">
            <div class="kpi-label"><span>In-Frame</span><span style="color:#f59e0b;">🎯</span></div>
            <div class="kpi-value" style="color: #f59e0b;">0</div>
            <div class="kpi-sub">Active Targets</div>
        </div>
        """, unsafe_allow_html=True)
    with m_uniq:
        kpi_uniq_box = st.empty()
        kpi_uniq_box.markdown("""
        <div class="kpi-card">
            <div class="kpi-label"><span>Unique IDs</span><span style="color:#a855f7;">🏷️</span></div>
            <div class="kpi-value" style="color: #a855f7;">0</div>
            <div class="kpi-sub">Cumulative Tracked</div>
        </div>
        """, unsafe_allow_html=True)
    with m_vram:
        kpi_vram_box = st.empty()
        kpi_vram_box.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label"><span>VRAM Footprint</span><span style="color:#38bdf8;">💾</span></div>
            <div class="kpi-value" style="color: #38bdf8;">{telemetry['vram_used_mb']:.0f} <span style="font-size: 0.9rem; color: #94a3b8;">MB</span></div>
            <div class="kpi-sub">{telemetry['vram_util_pct']}% of 4GB VRAM</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    stream_col, chart_col = st.columns([2, 1])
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

    if st.session_state.camera_running:
        cap = cv2.VideoCapture(int(cam_index))
        if not cap.isOpened():
            st.error(f"❌ Camera Index {cam_index} unavailable. Ensure camera is plugged in and accessible.")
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
                        st.warning("⚠️ Camera stream ended.")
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
                        # Update KPI cards
                        kpi_fps_box.markdown(f"""
                        <div class="kpi-card">
                            <div class="kpi-label"><span>Throughput</span><span style="color:#00f2fe;">⚡</span></div>
                            <div class="kpi-value" style="color: #00f2fe;">{stats['fps']:.1f} <span style="font-size: 0.9rem; color: #94a3b8;">FPS</span></div>
                            <div class="kpi-sub">Real-Time Framerate</div>
                        </div>
                        """, unsafe_allow_html=True)

                        kpi_lat_box.markdown(f"""
                        <div class="kpi-card">
                            <div class="kpi-label"><span>Latency</span><span style="color:#10b981;">⏱️</span></div>
                            <div class="kpi-value" style="color: #10b981;">{stats['inference_time_ms']:.1f} <span style="font-size: 0.9rem; color: #94a3b8;">ms</span></div>
                            <div class="kpi-sub">Pure Model Pass</div>
                        </div>
                        """, unsafe_allow_html=True)

                        kpi_cur_box.markdown(f"""
                        <div class="kpi-card">
                            <div class="kpi-label"><span>In-Frame</span><span style="color:#f59e0b;">🎯</span></div>
                            <div class="kpi-value" style="color: #f59e0b;">{stats['current_frame_detections']}</div>
                            <div class="kpi-sub">Active Targets</div>
                        </div>
                        """, unsafe_allow_html=True)

                        kpi_uniq_box.markdown(f"""
                        <div class="kpi-card">
                            <div class="kpi-label"><span>Unique IDs</span><span style="color:#a855f7;">🏷️</span></div>
                            <div class="kpi-value" style="color: #a855f7;">{unique_count}</div>
                            <div class="kpi-sub">Cumulative Tracked</div>
                        </div>
                        """, unsafe_allow_html=True)

                        # Plotly Cyber Bar Chart
                        if stats["cumulative_classes"]:
                            class_items = sorted(stats["cumulative_classes"].items(), key=lambda x: x[1], reverse=True)[:8]
                            fig = px.bar(
                                x=[v for k, v in class_items],
                                y=[k for k, v in class_items],
                                orientation="h",
                                color=[v for k, v in class_items],
                                color_continuous_scale=["#0284c7", "#00f2fe", "#10b981"],
                                labels={"x": "Count", "y": "Class"},
                            )
                            fig.update_layout(
                                title=dict(text="TARGET DISTRIBUTION", font=dict(family="Rajdhani", size=15, color="#38bdf8")),
                                paper_bgcolor="rgba(13, 20, 36, 0.75)",
                                plot_bgcolor="rgba(0,0,0,0)",
                                font=dict(family="Inter", color="#94a3b8", size=11),
                                margin=dict(l=10, r=10, t=35, b=10),
                                height=260,
                                coloraxis_showscale=False,
                                xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)", zeroline=False),
                                yaxis=dict(showgrid=False, autorange="reversed"),
                            )
                            chart_placeholder.plotly_chart(fig, use_container_width=True)

                    time.sleep(0.005)

            except Exception as e:
                st.error(f"Stream error: {e}")
            finally:
                cap.release()
                summary = analytics.end_session(unique_objects_count=unique_count)
                status_placeholder.success(f"Session finalized. {summary.get('total_detections', 0)} total detections captured.")

                csv_path = analytics.generate_csv_report()
                if os.path.exists(csv_path):
                    with open(csv_path, "rb") as f:
                        st.download_button(
                            label="📥 DOWNLOAD SESSION CSV",
                            data=f.read(),
                            file_name=os.path.basename(csv_path),
                            mime="text/csv",
                            use_container_width=True,
                        )


# ==========================================
# TAB 2: IMAGE DETECTION
# ==========================================
with tab_image:
    st.markdown("""
        <div style="font-family: 'Rajdhani', sans-serif; font-size: 1.3rem; font-weight: 700; color: #38bdf8; margin-bottom: 8px;">
            HIGH-PRECISION IMAGE INFERENCE
        </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Select Target Image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Upload an image to execute instant GPU inference with bounding boxes."
    )

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image_bgr is None:
            st.error("❌ Invalid image format.")
        else:
            detector = load_detector_model(model_option, device_option, resolution_option, conf_thresh, iou_thresh)
            detector.set_parameters(conf_thresh, iou_thresh, resolution_option)

            analytics = AnalyticsEngine(db)
            session_id = analytics.start_session("image", model_option, detector.device)

            with st.spinner("⚡ Running YOLO11 inference on RTX 3050..."):
                annotated_bgr, detections, infer_ms = detector.detect(
                    image_bgr, classes=selected_class_ids
                )
                stats = analytics.update_frame(detections, infer_ms)
                summary = analytics.end_session(unique_objects_count=len(detections))

            # Glassmorphic KPI Row
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-label"><span>Objects Found</span><span style="color:#00f2fe;">🎯</span></div>
                    <div class="kpi-value" style="color: #00f2fe;">{len(detections)}</div>
                    <div class="kpi-sub">Total Detections</div>
                </div>
                """, unsafe_allow_html=True)
            with k2:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-label"><span>Inference Time</span><span style="color:#10b981;">⏱️</span></div>
                    <div class="kpi-value" style="color: #10b981;">{infer_ms:.1f} <span style="font-size: 0.9rem; color: #94a3b8;">ms</span></div>
                    <div class="kpi-sub">Forward Pass Latency</div>
                </div>
                """, unsafe_allow_html=True)
            with k3:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-label"><span>Confidence Avg</span><span style="color:#a855f7;">📊</span></div>
                    <div class="kpi-value" style="color: #a855f7;">{stats['avg_confidence_pct']:.1f}%</div>
                    <div class="kpi-sub">Mean Confidence Score</div>
                </div>
                """, unsafe_allow_html=True)
            with k4:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-label"><span>Resolution</span><span style="color:#f59e0b;">📐</span></div>
                    <div class="kpi-value" style="color: #f59e0b;">{image_bgr.shape[1]}x{image_bgr.shape[0]}</div>
                    <div class="kpi-sub">{image_bgr.shape[2]} Channels BGR</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

            # Viewport Side-by-Side
            col_orig, col_annot = st.columns(2)
            with col_orig:
                st.markdown("<b style='color: #94a3b8;'>INPUT SOURCE</b>", unsafe_allow_html=True)
                st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
            with col_annot:
                st.markdown("<b style='color: #00f2fe;'>ANNOTATED DETECTIONS</b>", unsafe_allow_html=True)
                st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

            # Detection Records
            if detections:
                st.markdown("#### Detection Inventory")
                dets_df = pd.DataFrame([
                    {
                        "Class": d["class_name"],
                        "Confidence": f"{d['confidence']*100:.1f}%",
                        "Box Coordinates [x1, y1, x2, y2]": f"[{d['bbox'][0]:.1f}, {d['bbox'][1]:.1f}, {d['bbox'][2]:.1f}, {d['bbox'][3]:.1f}]"
                    }
                    for d in detections
                ])
                st.dataframe(dets_df, use_container_width=True)

            # Actions
            col_act1, col_act2 = st.columns(2)
            with col_act1:
                is_success, buffer = cv2.imencode(".jpg", annotated_bgr)
                if is_success:
                    st.download_button(
                        label="📥 DOWNLOAD ANNOTATED IMAGE",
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
                            label="📥 DOWNLOAD CSV REPORT",
                            data=f.read(),
                            file_name=f"report_{uploaded_file.name}.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )


# ==========================================
# TAB 3: VIDEO ANALYSIS
# ==========================================
with tab_video:
    st.markdown("""
        <div style="font-family: 'Rajdhani', sans-serif; font-size: 1.3rem; font-weight: 700; color: #38bdf8; margin-bottom: 8px;">
            BATCH VIDEO TRACKING & PIPELINE
        </div>
    """, unsafe_allow_html=True)

    uploaded_video = st.file_uploader(
        "Upload Source Video",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        help="Upload recorded video footage for automated tracking and trajectory generation."
    )

    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_video.name)[1])
        tfile.write(uploaded_video.read())
        tfile.flush()
        tfile.close()

        cap = cv2.VideoCapture(tfile.name)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        st.markdown(f"""
        <div class="sidebar-panel" style="margin: 12px 0;">
            <b style="color: #38bdf8;">File Info:</b> {uploaded_video.name} | <b>Frames:</b> {total_frames} | <b>Resolution:</b> {width}x{height} | <b>Base FPS:</b> {video_fps:.1f}
        </div>
        """, unsafe_allow_html=True)

        if st.button("🚀 INITIATE GPU BATCH PROCESSING", type="primary", use_container_width=True):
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

            out_video_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "outputs", "videos", f"processed_{uploaded_video.name}.mp4"
            )
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out_writer = cv2.VideoWriter(out_video_path, fourcc, video_fps, (width, height))

            processed_count = 0
            unique_count = 0
            start_t = time.time()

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
                    status_text.markdown(f"""
                        <span style="font-family: 'JetBrains Mono', monospace; color: #00f2fe;">
                            Frame {processed_count}/{total_frames} ({pct*100:.0f}%) | Latency: {infer_ms:.1f}ms | Tracked IDs: {unique_count}
                        </span>
                    """, unsafe_allow_html=True)
                    video_view.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

            cap.release()
            out_writer.release()
            total_duration = time.time() - start_t

            summary = analytics.end_session(unique_objects_count=unique_count)
            st.success(f"🎉 Pipeline Complete in {total_duration:.1f}s! Total Detections: {summary['total_detections']} | Unique Entities: {summary['unique_objects']}")

            col_v1, col_v2 = st.columns(2)
            with col_v1:
                if os.path.exists(out_video_path):
                    with open(out_video_path, "rb") as vf:
                        st.download_button(
                            label="📥 DOWNLOAD PROCESSED MP4",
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
                            label="📥 DOWNLOAD REPORT CSV",
                            data=f.read(),
                            file_name=f"report_{uploaded_video.name}.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )


# ==========================================
# TAB 4: HISTORY & DATABASE TELEMETRY
# ==========================================
with tab_history:
    st.markdown("""
        <div style="font-family: 'Rajdhani', sans-serif; font-size: 1.3rem; font-weight: 700; color: #38bdf8; margin-bottom: 8px;">
            SESSION AUDIT & HISTORICAL TELEMETRY
        </div>
    """, unsafe_allow_html=True)

    col_h_act1, col_h_act2, _ = st.columns([1, 1, 3])
    with col_h_act1:
        if st.button("🔄 REFRESH DATABASE", use_container_width=True):
            st.rerun()
    with col_h_act2:
        if st.button("🗑️ PURGE RECORDS", use_container_width=True):
            db.clear_all_history()
            st.success("Database records cleared.")
            st.rerun()

    sessions_df = db.get_recent_sessions(limit=50)

    if sessions_df.empty:
        st.info("No past detection sessions found in SQLite history.db.")
    else:
        st.markdown("#### Past Detection Sessions")
        st.dataframe(sessions_df, use_container_width=True)

        dist_df = db.get_class_distribution()
        if not dist_df.empty:
            st.markdown("#### Historical Class Breakdown")
            c_dist1, c_dist2 = st.columns([1, 1])
            with c_dist1:
                st.dataframe(dist_df, use_container_width=True)
            with c_dist2:
                fig_dist = px.pie(
                    dist_df,
                    names="class_name",
                    values="count",
                    hole=0.45,
                    color_discrete_sequence=["#00f2fe", "#10b981", "#a855f7", "#38bdf8", "#f59e0b"],
                )
                fig_dist.update_layout(
                    paper_bgcolor="rgba(13, 20, 36, 0.75)",
                    font=dict(family="Inter", color="#94a3b8"),
                    margin=dict(l=10, r=10, t=10, b=10),
                    height=280,
                )
                st.plotly_chart(fig_dist, use_container_width=True)

        session_ids = sessions_df["session_id"].tolist()
        chosen_session = st.selectbox("Inspect Individual Session Records", options=session_ids)
        if chosen_session:
            records_df = db.get_session_records(chosen_session)
            st.markdown(f"**Records for `{chosen_session}` ({len(records_df)} instances)**")
            st.dataframe(records_df, use_container_width=True)

            csv_target = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "outputs", "reports", f"{chosen_session}_export.csv"
            )
            db.export_session_to_csv(chosen_session, csv_target)
            if os.path.exists(csv_target):
                with open(csv_target, "rb") as f:
                    st.download_button(
                        label=f"📥 DOWNLOAD CSV FOR {chosen_session}",
                        data=f.read(),
                        file_name=f"{chosen_session}_export.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
