"""
Smart Analytics Engine for YOLO Vision AI
Aggregates real-time metrics, class frequencies, moving average FPS,
and coordinates with SQLite DatabaseManager for session persistence and CSV exports.
"""

import os
import time
import pandas as pd
from collections import defaultdict, deque
from datetime import datetime
from typing import Dict, List, Any, Optional

from database.db_manager import DatabaseManager

REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "reports")


class AnalyticsEngine:
    def __init__(self, db_manager: Optional[DatabaseManager] = None):
        self.db = db_manager if db_manager is not None else DatabaseManager()
        self.session_id: Optional[str] = None
        self.start_time: Optional[float] = None
        
        # Real-time running accumulators
        self.frame_count: int = 0
        self.total_detections: int = 0
        self.fps_history: deque = deque(maxlen=30)
        self.conf_history: deque = deque(maxlen=200)
        self.class_counts: Dict[str, int] = defaultdict(int)
        self.last_frame_time: Optional[float] = None

    def start_session(self, source_type: str, model_name: str, device: str) -> str:
        """Starts a new tracking / detection analytics session."""
        self.session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.start_time = time.time()
        self.frame_count = 0
        self.total_detections = 0
        self.fps_history.clear()
        self.conf_history.clear()
        self.class_counts.clear()
        self.last_frame_time = None

        self.db.create_session(
            session_id=self.session_id,
            source_type=source_type,
            model_name=model_name,
            device_used=device,
        )
        return self.session_id

    def update_frame(self, detections: List[Dict[str, Any]], inference_time_ms: float) -> Dict[str, Any]:
        """
        Updates analytics metrics with data from a newly processed frame.

        Args:
            detections: List of detection dicts from detector or tracker.
            inference_time_ms: Inference duration for the frame.

        Returns:
            Snapshot dict containing current FPS, frame counts, class counts, avg conf.
        """
        now = time.time()
        self.frame_count += 1
        num_dets = len(detections)
        self.total_detections += num_dets

        # Calculate FPS based on inter-frame delta
        if self.last_frame_time is not None:
            delta = now - self.last_frame_time
            if delta > 0:
                fps = 1.0 / delta
                self.fps_history.append(fps)
        self.last_frame_time = now

        # Update class frequencies and confidences
        current_frame_counts = defaultdict(int)
        for det in detections:
            cls_name = det.get("class_name", "unknown")
            conf = det.get("confidence", 0.0)
            self.class_counts[cls_name] += 1
            current_frame_counts[cls_name] += 1
            self.conf_history.append(conf)

        # Batch log to SQLite asynchronously or on frame
        if self.session_id and detections:
            self.db.log_detections(self.session_id, detections)

        avg_fps = sum(self.fps_history) / len(self.fps_history) if self.fps_history else (1000.0 / max(1.0, inference_time_ms))
        avg_conf = sum(self.conf_history) / len(self.conf_history) if self.conf_history else 0.0

        return {
            "fps": round(avg_fps, 1),
            "inference_time_ms": round(inference_time_ms, 1),
            "current_frame_detections": num_dets,
            "total_detections": self.total_detections,
            "avg_confidence_pct": round(avg_conf * 100, 1),
            "current_frame_classes": dict(current_frame_counts),
            "cumulative_classes": dict(self.class_counts),
        }

    def end_session(self, unique_objects_count: int = 0) -> Dict[str, Any]:
        """Finalizes the session and saves summary metrics to the database."""
        if not self.session_id:
            return {}

        avg_fps = sum(self.fps_history) / len(self.fps_history) if self.fps_history else 0.0
        avg_conf = sum(self.conf_history) / len(self.conf_history) if self.conf_history else 0.0

        self.db.finalize_session(
            session_id=self.session_id,
            total_detections=self.total_detections,
            unique_objects=unique_objects_count,
            avg_fps=avg_fps,
            avg_confidence=avg_conf,
        )

        summary = {
            "session_id": self.session_id,
            "total_frames": self.frame_count,
            "total_detections": self.total_detections,
            "unique_objects": unique_objects_count,
            "avg_fps": round(avg_fps, 1),
            "avg_confidence_pct": round(avg_conf * 100, 1),
            "class_distribution": dict(self.class_counts),
        }
        return summary

    def generate_csv_report(self, session_id: Optional[str] = None) -> str:
        """
        Generates and saves a CSV report for the specified session or current session.
        Returns the absolute path to the generated CSV file.
        """
        target_session = session_id or self.session_id
        if not target_session:
            target_session = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        os.makedirs(REPORTS_DIR, exist_ok=True)
        csv_filename = f"{target_session}_report.csv"
        csv_path = os.path.join(REPORTS_DIR, csv_filename)

        if session_id or self.session_id:
            success = self.db.export_session_to_csv(target_session, csv_path)
            if not success:
                # If no session records exist, export summary or all
                self.db.export_all_to_csv(csv_path)
        else:
            self.db.export_all_to_csv(csv_path)

        return csv_path

    def get_class_counts_df(self) -> pd.DataFrame:
        """Returns a Pandas DataFrame formatted for Streamlit charts."""
        if not self.class_counts:
            return pd.DataFrame(columns=["Object Class", "Count"])
        data = [{"Object Class": k, "Count": v} for k, v in self.class_counts.items()]
        return pd.DataFrame(data).sort_values(by="Count", ascending=False)
