"""
YOLO Object Tracker Engine
Implements persistent object tracking (ByteTrack / BoT-SORT) with trajectory history,
unique object counting, and movement path visualization.
"""

import time
import cv2
import numpy as np
import torch
from collections import defaultdict, deque
from typing import List, Dict, Any, Tuple, Optional, Set
from ultralytics import YOLO

from .gpu_monitor import GPUMonitor


class ObjectTracker:
    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        device: Optional[str] = None,
        imgsz: int = 416,
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.45,
        tracker_type: str = "bytetrack.yaml",
        trail_length: int = 30,
    ):
        self.model_name = model_name
        self.imgsz = imgsz
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.tracker_type = tracker_type
        self.trail_length = trail_length

        if device is None:
            self.device = GPUMonitor.get_optimal_device()
        else:
            self.device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

        self.model = YOLO(self.model_name)
        self.model.to(self.device)
        self.names = self.model.names if hasattr(self.model, "names") else {}

        # Trajectory history for movement trails: track_id -> deque of (cx, cy)
        self.track_history = defaultdict(lambda: deque(maxlen=self.trail_length))
        
        # Set of all unique tracking IDs seen in this session
        self.unique_ids: Set[int] = set()
        self.unique_counts_by_class: Dict[str, Set[int]] = defaultdict(set)

        # Consistent color map for tracking IDs
        np.random.seed(101)
        self.colors = [
            (int(c[0]), int(c[1]), int(c[2]))
            for c in np.random.randint(50, 240, size=(250, 3))
        ]

    def reset(self):
        """Resets tracking state and historical counts."""
        self.track_history.clear()
        self.unique_ids.clear()
        self.unique_counts_by_class.clear()

    def set_parameters(self, conf_thresh: Optional[float] = None, iou_thresh: Optional[float] = None, imgsz: Optional[int] = None):
        """Update runtime inference parameters dynamically."""
        if conf_thresh is not None:
            self.conf_thresh = float(conf_thresh)
        if iou_thresh is not None:
            self.iou_thresh = float(iou_thresh)
        if imgsz is not None:
            self.imgsz = int(imgsz)

    def track(
        self,
        frame: np.ndarray,
        classes: Optional[List[int]] = None,
        draw_trails: bool = True,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]], float, int]:
        """
        Runs object tracking on a video or webcam frame.

        Args:
            frame: Input BGR image from OpenCV.
            classes: Optional list of class IDs to filter.
            draw_trails: If True, draws motion trails following tracked objects.

        Returns:
            annotated_frame: Frame with bounding boxes, tracking badges, and trails.
            detections: List of detection and tracking records.
            inference_time_ms: Pure model inference time.
            total_unique_count: Cumulative count of unique tracked objects.
        """
        start_time = time.perf_counter()

        # Run YOLO tracking (persist=True maintains track IDs between frames)
        results = self.model.track(
            source=frame,
            persist=True,
            device=self.device,
            imgsz=self.imgsz,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            classes=classes,
            tracker=self.tracker_type,
            verbose=False,
        )

        inference_time_ms = (time.perf_counter() - start_time) * 1000.0

        detections: List[Dict[str, Any]] = []
        annotated_frame = frame.copy()

        if not results or len(results) == 0:
            return annotated_frame, detections, inference_time_ms, len(self.unique_ids)

        result = results[0]
        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            return annotated_frame, detections, inference_time_ms, len(self.unique_ids)

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        
        # Track IDs (may be None if object was not yet assigned an ID)
        track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(xyxy)

        for i in range(len(xyxy)):
            box = xyxy[i]
            conf = float(confs[i])
            cls_id = int(cls_ids[i])
            track_id = int(track_ids[i]) if track_ids[i] is not None else None
            class_name = self.names.get(cls_id, f"Class {cls_id}")

            if track_id is not None:
                self.unique_ids.add(track_id)
                self.unique_counts_by_class[class_name].add(track_id)

                # Store center point for trajectory trail
                cx = int((box[0] + box[2]) / 2.0)
                cy = int((box[1] + box[3]) / 2.0)
                self.track_history[track_id].append((cx, cy))

            detections.append({
                "class_id": cls_id,
                "class_name": class_name,
                "confidence": conf,
                "bbox": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                "track_id": track_id,
            })

            # Render bounding box with tracking ID
            color = self.colors[(track_id if track_id is not None else cls_id) % len(self.colors)]
            self._draw_tracked_box(annotated_frame, box, class_name, conf, track_id, color)

            # Draw trajectory trail
            if draw_trails and track_id is not None and len(self.track_history[track_id]) > 1:
                points = np.array(self.track_history[track_id], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(annotated_frame, [points], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

        return annotated_frame, detections, inference_time_ms, len(self.unique_ids)

    def _draw_tracked_box(
        self,
        frame: np.ndarray,
        box: np.ndarray,
        label: str,
        confidence: float,
        track_id: Optional[int],
        color: Tuple[int, int, int],
    ):
        """Draws bounding box with high-visibility tracking label."""
        x1, y1, x2, y2 = map(int, box)
        h, w, _ = frame.shape
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        # Main box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)

        # Label: e.g. "ID:4 | person 88%"
        if track_id is not None:
            text = f"ID:{track_id} | {label} {confidence * 100:.0f}%"
        else:
            text = f"{label} {confidence * 100:.0f}%"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        badge_y1 = max(0, y1 - th - 8)
        badge_y2 = y1
        badge_x2 = min(w - 1, x1 + tw + 8)

        cv2.rectangle(frame, (x1, badge_y1), (badge_x2, badge_y2), color, -1)
        lum = 0.299 * color[2] + 0.587 * color[1] + 0.114 * color[0]
        text_color = (0, 0, 0) if lum > 140 else (255, 255, 255)

        cv2.putText(
            frame,
            text,
            (x1 + 4, badge_y2 - 4),
            font,
            font_scale,
            text_color,
            thickness,
            lineType=cv2.LINE_AA,
        )

    def get_unique_counts_by_class(self) -> Dict[str, int]:
        """Returns map of class_name -> unique object count."""
        return {cls_name: len(ids) for cls_name, ids in self.unique_counts_by_class.items()}
