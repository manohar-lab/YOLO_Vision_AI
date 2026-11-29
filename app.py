"""
YOLO Vision AI - Modern Streamlit Dashboard
Real-time object detection and tracking optimized for NVIDIA RTX 3050 (4GB VRAM).
Supports Live Webcam, Image Upload, Video Analysis, and SQLite History Analytics.
"""

import os
import time
import tempfile
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from modules.gpu_monitor import GPUMonitor
from modules.detector import ObjectDetector
from modules.tracker import ObjectTracker
from modules.analytics import AnalyticsEngine
from database.db_manager import DatabaseManager

# Page Configuration
st.set_page_config(
    page_title="YOLO Vision AI | RTX 3050",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Dark Theme & Card Styling
st.markdown("""
<style>
    /* Dark Theme Styles */
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
    }
    
    /* Top Header Banner */
    .main-header {
        background: linear-gradient(135deg, #161b22 0%, #1f2937 100%);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 24px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .main-header h1 {
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0;
        background: linear-gradient(90deg, #58a6ff 0%, #3fb950 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .main-header p {
        color: #8b949e;
        margin: 4px 0 0 0;
        font-size: 0.95rem;
    }
    
    /* Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 12px 16px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
    }
    div[data-testid="stMetric"]:hover {
        border-color: #58a6ff;
        transition: border-color 0.2s ease-in-out;
    }
    div[data-testid="stMetricValue"] {
        color: #58a6ff !important;
        font-weight: 700 !important;
        font-size: 1.6rem !important;
    }
    
    /* Hardware Card */
    .gpu-card {
        background: #161b22;
        border-left: 4px solid #3fb950;
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 16px;
        font-size: 0.85rem;
    }
    
    /* Buttons */
    .stButton>button {
        border-radius: 6px;
        font-weight: 600;
        transition: all 0.2s;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px 6px 0 0;
        padding: 10px 18px;
        font-weight: 600;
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


# Sidebar Configuration
with st.sidebar:
    st.markdown("### ⚡ System & GPU Telemetry")
    telemetry = gpu_mon.get_telemetry()

    if telemetry["cuda_available"]:
        st.markdown(f"""
        <div class="gpu-card">
            <strong style="color: #3fb950;">🟢 Hardware Accelerated</strong><br>
            <b>GPU:</b> {telemetry['gpu_name']}<br>
            <b>VRAM:</b> {telemetry['vram_used_mb']:.0f} / {telemetry['vram_total_mb']:.0f} MB ({telemetry['vram_util_pct']}%)<br>
            <b>GPU Load:</b> {telemetry['gpu_util_pct']}% | <b>Temp:</b> {telemetry['temperature_c']}°C
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="gpu-card" style="border-left-color: #d29922;">
            <strong style="color: #d29922;">🟡 CPU Mode</strong><br>
            CUDA unavailable. Running inference on CPU.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### ⚙️ Inference Configuration")

    device_option = st.selectbox(
        "Compute Device",
        options=["cuda:0", "cpu"] if telemetry["cuda_available"] else ["cpu"],
        index=0,
        help="NVIDIA RTX 3050 CUDA acceleration or CPU fallback."
    )

    model_option = st.selectbox(
        "Model Architecture",
        options=["yolo11n.pt", "yolo11s.pt"],
        index=0,
        help="Default: YOLO11 Nano (optimized for 4GB VRAM)."
    )

    resolution_option = st.select_slider(
        "Image Resolution (imgsz)",
        options=[320, 416, 512, 640],
        value=416,
        help="416 is recommended for real-time RTX 3050 4GB VRAM throughput."
    )

    conf_thresh = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=1.00,
        value=0.35,
        step=0.05,
        help="Minimum confidence percentage for bounding boxes."
    )

    iou_thresh = st.slider(
        "IoU Threshold (NMS)",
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

    # Class filter options from YOLO
    temp_detector = load_detector_model(model_option, device_option, resolution_option, conf_thresh, iou_thresh)
    all_classes = list(temp_detector.names.values())
    selected_classes_names = st.multiselect(
        "Filter Specific Classes (Optional)",
        options=all_classes,
        default=[],
        help="Leave empty to detect all 80 COCO classes."
    )
    selected_class_ids = (
        [k for k, v in temp_detector.names.items() if v in selected_classes_names]
        if selected_classes_names else None
    )


# Header
st.markdown("""
<div class="main-header">
    <div>
        <h1>⚡ YOLO Vision AI</h1>
        <p>Real-Time Object Detection, Tracking & GPU Telemetry System | NVIDIA RTX 3050</p>
    </div>
</div>
""", unsafe_allow_html=True)


# Main Interface Tabs
tab_webcam, tab_image, tab_video, tab_history = st.tabs([
    "📹 Live Webcam",
    "🖼️ Image Detection",
    "🎞️ Video Analysis",
    "📊 History & Analytics"
])


# ==========================================
# TAB 1: LIVE WEBCAM
# ==========================================
with tab_webcam:
    st.subheader("Live Camera Stream & Tracking")
    
    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([1, 1, 2])
    with c_ctrl1:
        cam_index = st.number_input("Webcam Device Index", min_value=0, max_value=4, value=0, step=1)
    with c_ctrl2:
        draw_trails = st.checkbox("Draw Motion Trails", value=True)
    
    # Session Controls
    c_btn1, c_btn2, _ = st.columns([1, 1, 3])
    with c_btn1:
        start_button = st.button("▶️ Start Camera", key="cam_start", type="primary", use_container_width=True)
    with c_btn2:
        stop_button = st.button("⏹️ Stop Camera", key="cam_stop", use_container_width=True)

    # Metrics Layout
    m1, m2, m3, m4, m5 = st.columns(5)
    kpi_fps = m1.metric("Real-Time FPS", "0.0")
    kpi_infer = m2.metric("Latency", "0.0 ms")
    kpi_current = m3.metric("Current Frame", "0")
    kpi_unique = m4.metric("Unique Tracked", "0")
    kpi_vram = m5.metric("VRAM Used", f"{telemetry['vram_used_mb']:.0f} MB")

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
            st.error(f"❌ Could not access webcam at index {cam_index}. Please verify that a camera is connected, permissions are enabled, and no other app is using it.")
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
                        st.warning("⚠️ Frame acquisition ended or signal lost.")
                        break

                    frame_i += 1

                    # Run model
                    if pipeline_mode.startswith("Object Tracking"):
                        annotated, detections, infer_ms, unique_count = tracker.track(
                            frame, classes=selected_class_ids, draw_trails=draw_trails
                        )
                    else:
                        annotated, detections, infer_ms = detector.detect(
                            frame, classes=selected_class_ids
                        )
                        unique_count = len(detections)

                    # Analytics update
                    stats = analytics.update_frame(detections, infer_ms)

                    # Update video frame in UI (Convert BGR to RGB)
                    rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

                    # Update KPIs periodically
                    if frame_i % 3 == 0:
                        kpi_fps.metric("Real-Time FPS", f"{stats['fps']:.1f}")
                        kpi_infer.metric("Latency", f"{stats['inference_time_ms']:.1f} ms")
                        kpi_current.metric("Current Frame", str(stats["current_frame_detections"]))
                        kpi_unique.metric("Unique Tracked", str(unique_count))
                        current_tel = gpu_mon.get_telemetry()
                        kpi_vram.metric("VRAM Used", f"{current_tel['vram_used_mb']:.0f} MB")

                        # Live class counts bar chart
                        if stats["cumulative_classes"]:
                            chart_df = pd.DataFrame(
                                list(stats["cumulative_classes"].items()),
                                columns=["Class", "Count"]
                            ).sort_values(by="Count", ascending=False).head(10)
                            chart_placeholder.bar_chart(chart_df.set_index("Class"))

                    time.sleep(0.005)

            except Exception as e:
                st.error(f"Error during video loop: {e}")
            finally:
                cap.release()
                summary = analytics.end_session(unique_objects_count=unique_count)
                status_placeholder.success(f"✅ Camera stopped. Session saved! Total Detections: {summary.get('total_detections', 0)}")
                
                # Provide CSV download for the ended webcam session
                csv_path = analytics.generate_csv_report()
                if os.path.exists(csv_path):
                    with open(csv_path, "rb") as f:
                        st.download_button(
                            label="📥 Download Session CSV Report",
                            data=f.read(),
                            file_name=os.path.basename(csv_path),
                            mime="text/csv",
                        )


# ==========================================
# TAB 2: IMAGE DETECTION
# ==========================================
with tab_image:
    st.subheader("Single & Batch Image Object Detection")

    uploaded_file = st.file_uploader(
        "Upload an Image File",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Upload standard image files for instant GPU-accelerated inference."
    )

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image_bgr is None:
            st.error("❌ Unable to decode image. Please check the file format.")
        else:
            detector = load_detector_model(model_option, device_option, resolution_option, conf_thresh, iou_thresh)
            detector.set_parameters(conf_thresh, iou_thresh, resolution_option)

            analytics = AnalyticsEngine(db)
            session_id = analytics.start_session("image", model_option, detector.device)

            with st.spinner("Processing image on GPU..."):
                annotated_bgr, detections, infer_ms = detector.detect(
                    image_bgr, classes=selected_class_ids
                )
                stats = analytics.update_frame(detections, infer_ms)
                summary = analytics.end_session(unique_objects_count=len(detections))

            # Image display: Before vs After
            col_orig, col_annot = st.columns(2)
            with col_orig:
                st.markdown("#### Original Image")
                st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
            with col_annot:
                st.markdown("#### Annotated Detections")
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                st.image(annotated_rgb, use_container_width=True)

            # Metrics
            im_m1, im_m2, im_m3 = st.columns(3)
            im_m1.metric("Objects Found", len(detections))
            im_m2.metric("Inference Time", f"{infer_ms:.1f} ms")
            im_m3.metric("Avg Confidence", f"{stats['avg_confidence_pct']}%")

            # Detections Table
            if detections:
                st.markdown("#### Detection Details")
                dets_df = pd.DataFrame([
                    {
                        "Class": d["class_name"],
                        "Confidence": f"{d['confidence']*100:.1f}%",
                        "Bounding Box (x1, y1, x2, y2)": f"[{d['bbox'][0]:.0f}, {d['bbox'][1]:.0f}, {d['bbox'][2]:.0f}, {d['bbox'][3]:.0f}]"
                    }
                    for d in detections
                ])
                st.dataframe(dets_df, use_container_width=True)

            # Download Buttons
            c_d1, c_d2 = st.columns(2)
            with c_d1:
                # Save annotated image to buffer
                is_success, buffer = cv2.imencode(".jpg", annotated_bgr)
                if is_success:
                    st.download_button(
                        label="📥 Download Annotated Image",
                        data=buffer.tobytes(),
                        file_name=f"detected_{uploaded_file.name}",
                        mime="image/jpeg",
                    )
            with c_d2:
                csv_path = analytics.generate_csv_report()
                if os.path.exists(csv_path):
                    with open(csv_path, "rb") as f:
                        st.download_button(
                            label="📥 Download Detection CSV",
                            data=f.read(),
                            file_name=f"report_{uploaded_file.name}.csv",
                            mime="text/csv",
                        )


# ==========================================
# TAB 3: VIDEO ANALYSIS
# ==========================================
with tab_video:
    st.subheader("Video File Detection & Tracking")

    uploaded_video = st.file_uploader(
        "Upload a Video File",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        help="Upload a video file to run frame-by-frame object tracking."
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

        st.info(f"📹 Video loaded: {total_frames} frames | {width}x{height} @ {video_fps:.1f} FPS")

        if st.button("🚀 Process Video", type="primary"):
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

            # Output video writer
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
                    status_text.text(f"Processing frame {processed_count}/{total_frames} | Inference: {infer_ms:.1f} ms | FPS: {stats['fps']:.1f}")
                    video_view.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

            cap.release()
            out_writer.release()
            total_duration = time.time() - start_t

            summary = analytics.end_session(unique_objects_count=unique_count)
            st.success(f"🎉 Processing complete in {total_duration:.1f}s! Total Detections: {summary['total_detections']}, Unique Objects: {summary['unique_objects']}")

            # Download processed video and report
            col_v1, col_v2 = st.columns(2)
            with col_v1:
                if os.path.exists(out_video_path):
                    with open(out_video_path, "rb") as vf:
                        st.download_button(
                            label="📥 Download Processed Video",
                            data=vf.read(),
                            file_name=f"processed_{uploaded_video.name}",
                            mime="video/mp4",
                        )
            with col_v2:
                csv_path = analytics.generate_csv_report()
                if os.path.exists(csv_path):
                    with open(csv_path, "rb") as f:
                        st.download_button(
                            label="📥 Download Video CSV Report",
                            data=f.read(),
                            file_name=f"report_{uploaded_video.name}.csv",
                            mime="text/csv",
                        )


# ==========================================
# TAB 4: HISTORY & ANALYTICS
# ==========================================
with tab_history:
    st.subheader("Detection History & Database Telemetry")

    col_h_act1, col_h_act2, _ = st.columns([1, 1, 3])
    with col_h_act1:
        if st.button("🔄 Refresh History", use_container_width=True):
            st.rerun()
    with col_h_act2:
        if st.button("🗑️ Clear History", use_container_width=True):
            db.clear_all_history()
            st.success("History database cleared.")
            st.rerun()

    # Sessions Table
    sessions_df = db.get_recent_sessions(limit=50)

    if sessions_df.empty:
        st.info("No past detection sessions found in SQLite history.db. Run a detection to generate logs.")
    else:
        st.markdown("#### Past Detection Sessions")
        st.dataframe(sessions_df, use_container_width=True)

        # Class Distribution overall
        st.markdown("#### Overall Detected Object Distribution")
        dist_df = db.get_class_distribution()
        if not dist_df.empty:
            c_dist1, c_dist2 = st.columns([1, 1])
            with c_dist1:
                st.dataframe(dist_df, use_container_width=True)
            with c_dist2:
                st.bar_chart(dist_df.set_index("class_name")["count"])

        # Session Detail Explorer
        session_ids = sessions_df["session_id"].tolist()
        chosen_session = st.selectbox("Inspect Specific Session Records", options=session_ids)
        if chosen_session:
            records_df = db.get_session_records(chosen_session)
            st.markdown(f"**Records for `{chosen_session}` ({len(records_df)} instances)**")
            st.dataframe(records_df, use_container_width=True)

            # Export button
            csv_target = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "outputs", "reports", f"{chosen_session}_export.csv"
            )
            db.export_session_to_csv(chosen_session, csv_target)
            if os.path.exists(csv_target):
                with open(csv_target, "rb") as f:
                    st.download_button(
                        label=f"📥 Download CSV for {chosen_session}",
                        data=f.read(),
                        file_name=f"{chosen_session}_export.csv",
                        mime="text/csv",
                    )
