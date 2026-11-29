"""
YOLO Vision AI - Standalone CLI & Real-Time Pipeline
Supports Webcam, Image, and Video Object Detection & Tracking with GPU Acceleration.
"""

import os
import sys
import argparse
import time
import cv2
import numpy as np

from modules.gpu_monitor import GPUMonitor
from modules.detector import ObjectDetector
from modules.tracker import ObjectTracker
from modules.analytics import AnalyticsEngine
from database.db_manager import DatabaseManager


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO Vision AI - Real-Time Detection & Tracking")
    parser.add_argument("--source", type=str, default="0", help="Webcam index (e.g. '0') or file path (image/video)")
    parser.add_argument("--mode", type=str, choices=["detect", "track"], default="track", help="Inference mode")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="YOLO model weight name")
    parser.add_argument("--device", type=str, default=None, help="Device to use ('cuda:0' or 'cpu')")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold (0.0 to 1.0)")
    parser.add_argument("--imgsz", type=int, default=416, help="Inference image resolution (default 416)")
    parser.add_argument("--save", action="store_true", help="Save output to outputs/ directory")
    parser.add_argument("--no-view", action="store_true", help="Do not open OpenCV display window")
    parser.add_argument("--report", action="store_true", help="Generate CSV report upon completion")
    return parser.parse_args()


def draw_hud(frame: np.ndarray, fps: float, total_dets: int, unique_count: int, gpu_text: str):
    """Draws an informative, sleek heads-up-display on the frame."""
    h, w, _ = frame.shape
    # Dark semi-transparent top banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 42), (20, 20, 24), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Info texts
    fps_text = f"FPS: {fps:.1f}"
    stat_text = f"Detections: {total_dets} | Unique: {unique_count}"

    cv2.putText(frame, fps_text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 128), 2, cv2.LINE_AA)
    cv2.putText(frame, stat_text, (160, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    # GPU telemetry on right
    font_scale = 0.45
    (gw, gh), _ = cv2.getTextSize(gpu_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    cv2.putText(frame, gpu_text, (max(w - gw - 12, 450), 28), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (100, 220, 255), 1, cv2.LINE_AA)


def process_image(args, gpu_mon, db_manager):
    img_path = args.source
    if not os.path.exists(img_path):
        print(f"[ERROR] Image file does not exist: {img_path}")
        return

    frame = cv2.imread(img_path)
    if frame is None:
        print(f"[ERROR] Failed to load image: {img_path}")
        return

    detector = ObjectDetector(
        model_name=args.model,
        device=args.device,
        imgsz=args.imgsz,
        conf_thresh=args.conf,
    )
    analytics = AnalyticsEngine(db_manager)
    analytics.start_session("image", args.model, detector.device)

    annotated_frame, detections, infer_ms = detector.detect(frame)
    stats = analytics.update_frame(detections, infer_ms)
    summary = analytics.end_session(unique_objects_count=len(detections))

    print(f"\nDetection Results for {os.path.basename(img_path)}:")
    print(f"Device Used     : {detector.device}")
    print(f"Inference Time  : {infer_ms:.1f} ms")
    print(f"Objects Found   : {len(detections)}")
    for cls_name, count in stats["cumulative_classes"].items():
        print(f" - {cls_name}: {count}")

    if args.save:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "images")
        os.makedirs(out_dir, exist_ok=True)
        out_name = f"detected_{os.path.basename(img_path)}"
        out_path = os.path.join(out_dir, out_name)
        cv2.imwrite(out_path, annotated_frame)
        print(f"[SAVED] Output saved to: {out_path}")

    if args.report:
        report_path = analytics.generate_csv_report()
        print(f"[SAVED] CSV Report generated: {report_path}")

    if not args.no_view:
        cv2.imshow("YOLO Vision AI - Image Detection", annotated_frame)
        print("Press any key in the image window to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def process_video_or_webcam(args, gpu_mon, db_manager):
    is_webcam = args.source.isdigit()
    source_val = int(args.source) if is_webcam else args.source

    cap = cv2.VideoCapture(source_val)
    if not cap.isOpened():
        if is_webcam:
            print(f"[ERROR] Could not open webcam device index {source_val}. Please check if the camera is connected or in use.")
        else:
            print(f"[ERROR] Could not open video file: {args.source}")
        return

    # Frame properties
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0

    mode = args.mode
    device = args.device or GPUMonitor.get_optimal_device()

    if mode == "track":
        engine = ObjectTracker(
            model_name=args.model,
            device=device,
            imgsz=args.imgsz,
            conf_thresh=args.conf,
        )
    else:
        engine = ObjectDetector(
            model_name=args.model,
            device=device,
            imgsz=args.imgsz,
            conf_thresh=args.conf,
        )

    analytics = AnalyticsEngine(db_manager)
    analytics.start_session("webcam" if is_webcam else "video", args.model, engine.device)

    # Video writer if --save is requested
    writer = None
    if args.save:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "videos")
        os.makedirs(out_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        prefix = "webcam" if is_webcam else os.path.splitext(os.path.basename(args.source))[0]
        out_path = os.path.join(out_dir, f"{prefix}_out_{timestamp}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps_in, (w, h))
        print(f"[INFO] Recording to: {out_path}")

    print(f"\n[STARTING] Pipeline running on {engine.device.upper()} (Mode: {mode.upper()})...")
    print("Controls: Press 'q' or 'ESC' to stop.")

    unique_count = 0
    gpu_telemetry_str = gpu_mon.format_telemetry_string()
    telemetry_refresh_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Process frame
            if mode == "track":
                annotated_frame, detections, infer_ms, unique_count = engine.track(frame)
            else:
                annotated_frame, detections, infer_ms = engine.detect(frame)
                unique_count = len(detections)

            stats = analytics.update_frame(detections, infer_ms)

            # Update GPU telemetry string every 0.5s to minimize NVML overhead
            if time.time() - telemetry_refresh_time > 0.5:
                gpu_telemetry_str = gpu_mon.format_telemetry_string()
                telemetry_refresh_time = time.time()

            # Draw HUD
            draw_hud(annotated_frame, stats["fps"], stats["total_detections"], unique_count, gpu_telemetry_str)

            if writer:
                writer.write(annotated_frame)

            if not args.no_view:
                cv2.imshow("YOLO Vision AI - Live Feed", annotated_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    print("\n[INFO] User requested stop.")
                    break

    except KeyboardInterrupt:
        print("\n[INFO] Stopped by KeyboardInterrupt.")
    finally:
        cap.release()
        if writer:
            writer.release()
        if not args.no_view:
            cv2.destroyAllWindows()

        summary = analytics.end_session(unique_objects_count=unique_count)
        print("\n" + "=" * 50)
        print("              SESSION SUMMARY              ")
        print("=" * 50)
        print(f"Session ID       : {summary.get('session_id')}")
        print(f"Total Frames     : {summary.get('total_frames')}")
        print(f"Total Detections : {summary.get('total_detections')}")
        print(f"Unique Objects   : {summary.get('unique_objects')}")
        print(f"Average FPS      : {summary.get('avg_fps')}")
        print(f"Average Conf     : {summary.get('avg_confidence_pct')}%")
        print("Class Breakdown  :")
        for cls_name, cnt in summary.get("class_distribution", {}).items():
            print(f"  * {cls_name}: {cnt}")
        print("=" * 50)

        if args.report:
            report_path = analytics.generate_csv_report()
            print(f"[REPORT] Exported session CSV to: {report_path}")


def main():
    args = parse_args()
    gpu_mon = GPUMonitor()
    db_manager = DatabaseManager()

    # Determine input type
    if args.source.isdigit():
        process_video_or_webcam(args, gpu_mon, db_manager)
    else:
        ext = os.path.splitext(args.source)[1].lower()
        if ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
            process_image(args, gpu_mon, db_manager)
        elif ext in [".mp4", ".avi", ".mov", ".mkv", ".webm"]:
            process_video_or_webcam(args, gpu_mon, db_manager)
        else:
            print(f"[ERROR] Unsupported file extension: {ext}")


if __name__ == "__main__":
    main()
