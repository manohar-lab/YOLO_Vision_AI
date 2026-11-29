"""
YOLO Object Detection Engine
Optimized for NVIDIA RTX 3050 (4GB VRAM) using YOLO11 Nano (yolo11n.pt) and 416 imgsz.
Supports CUDA acceleration with automatic fallback to CPU.
"""

import os
import time
import cv2
import numpy as np
import torch
from typing import List, Dict, Any, Tuple, Optional, Set
from ultralytics import YOLO

from .gpu_monitor import GPUMonitor

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


class ObjectDetector:
    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        device: Optional[str] = None,
        imgsz: int = 416,
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.45,
    ):
        self.model_name = model_name
        self.imgsz = imgsz
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh

        # Auto-detect optimal device (CUDA on RTX 3050 or CPU fallback)
        if device is None:
            self.device = GPUMonitor.get_optimal_device()
        else:
            self.device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

        # Model weights path
        self.model_path = os.path.join(MODELS_DIR, self.model_name)
        if not os.path.exists(self.model_path):
            # Ultralytics will download to working directory or cache, save copy in models/
            self.model = YOLO(self.model_name)
        else:
            self.model = YOLO(self.model_path)

        # Move to target device
        self.model.to(self.device)

        # Cache class names
        self.names = self.model.names if hasattr(self.model, "names") else {}

        # Distinct color palette for bounding boxes (visually appealing contrast)
        np.random.seed(42)
        self.colors = [
            (int(c[0]), int(c[1]), int(c[2]))
            for c in np.random.randint(50, 240, size=(len(self.names) if self.names else 100, 3))
        ]

    def set_parameters(self, conf_thresh: Optional[float] = None, iou_thresh: Optional[float] = None, imgsz: Optional[int] = None):
        """Update runtime inference parameters dynamically."""
        if conf_thresh is not None:
            self.conf_thresh = float(conf_thresh)
        if iou_thresh is not None:
            self.iou_thresh = float(iou_thresh)
        if imgsz is not None:
            self.imgsz = int(imgsz)

    def detect(
        self,
        frame: np.ndarray,
        classes: Optional[List[int]] = None,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]], float]:
        """
        Runs object detection on a single frame.

        Args:
            frame: Input BGR image from OpenCV.
            classes: Optional list of class IDs to filter.

        Returns:
            annotated_frame: Frame with rendered bounding boxes & labels.
            detections: List of detection dictionaries.
            inference_time_ms: Pure model inference time in milliseconds.
        """
        start_time = time.perf_counter()

        # Run YOLO inference
        results = self.model.predict(
            source=frame,
            device=self.device,
            imgsz=self.imgsz,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            classes=classes,
            verbose=False,
        )

        inference_time_ms = (time.perf_counter() - start_time) * 1000.0

        detections: List[Dict[str, Any]] = []
        annotated_frame = frame.copy()

        if not results or len(results) == 0:
            return annotated_frame, detections, inference_time_ms

        result = results[0]
        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            return annotated_frame, detections, inference_time_ms

        # Extract box attributes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)

        for i in range(len(xyxy)):
            box = xyxy[i]
            conf = float(confs[i])
            cls_id = int(cls_ids[i])
            class_name = self.names.get(cls_id, f"Class {cls_id}")

            detections.append({
                "class_id": cls_id,
                "class_name": class_name,
                "confidence": conf,
                "bbox": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                "track_id": None,
            })

            # Render bounding box and label
            self._draw_box(annotated_frame, box, class_name, conf, cls_id)

        return annotated_frame, detections, inference_time_ms

    def _draw_box(
        self,
        frame: np.ndarray,
        box: np.ndarray,
        label: str,
        confidence: float,
        cls_id: int,
        track_id: Optional[int] = None,
    ):
        """Draws anti-aliased bounding boxes with high-readability badge labels."""
        x1, y1, x2, y2 = map(int, box)
        h, w, _ = frame.shape
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        color = self.colors[cls_id % len(self.colors)]

        # Box border
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)

        # Label text: e.g. "person #2 87%" or "car 91%"
        if track_id is not None:
            text = f"#{track_id} {label} {confidence * 100:.0f}%"
        else:
            text = f"{label} {confidence * 100:.0f}%"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        # Label badge background
        badge_y1 = max(0, y1 - th - 8)
        badge_y2 = y1
        badge_x2 = min(w - 1, x1 + tw + 8)

        cv2.rectangle(frame, (x1, badge_y1), (badge_x2, badge_y2), color, -1)
        # Contrasting text (dark or light depending on color luminance)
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
