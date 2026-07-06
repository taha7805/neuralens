"""
yolo_detector.py — Multi-model YOLOv8 detection wrapper
========================================================
Supports three detection backends:

1. Standard YOLOv8 (COCO-80)          → yolov8n/s/m/l/x.pt
2. Open Images V7 (601 classes)        → yolov8n-oiv7.pt
3. YOLO-World open-vocabulary          → yolov8s-worldv2.pt  (text prompts)

Auto-downloaded from ultralytics on first use.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from utils.helpers import color_palette, format_confidence
from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    box: Tuple[int, int, int, int]   # x1, y1, x2, y2


# ── Model registry ────────────────────────────────────────────────────────────

MODEL_REGISTRY = {
    "coco80": {
        "weights": "yolov8n.pt",
        "label":   "YOLOv8n — COCO-80",
        "classes": 80,
        "desc":    "Standard: person, car, laptop, cup, dog, cat… (80 classes)",
        "type":    "standard",
    },
    "coco80s": {
        "weights": "yolov8s.pt",
        "label":   "YOLOv8s — COCO-80 (larger)",
        "classes": 80,
        "desc":    "More accurate than yolov8n, same 80 classes",
        "type":    "standard",
    },
    "oiv7": {
        "weights": "yolov8n-oiv7.pt",
        "label":   "YOLOv8n — Open Images V7 (601 classes)",
        "classes": 601,
        "desc":    "Padlock, Binoculars, Key, Bread, Egg, Dice, Radio… (601 classes)",
        "type":    "standard",
    },
    "world": {
        "weights": "yolov8s-worldv2.pt",
        "label":   "YOLO-World — Open Vocabulary (unlimited)",
        "classes": None,
        "desc":    "Detect ANY object by typing its name — no class limit",
        "type":    "world",
    },
}


class YOLODetector:
    """
    Unified YOLOv8 detector supporting COCO-80, Open Images V7, and YOLO-World.

    Args:
        model_path:    Path or name of weights file (auto-downloaded if not found locally).
        confidence:    Default confidence threshold.
        iou:           NMS IoU threshold.
        device:        "cpu" or "0" / "cuda".
        model_type:    "standard" or "world" (YOLO-World open-vocabulary).
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.25,
        iou: float = 0.45,
        device: str = "cpu",
        model_type: str = "standard",
    ) -> None:
        self.confidence  = confidence
        self.iou         = iou
        self.device      = device
        self.model_type  = model_type
        self.model_path  = model_path
        self._model      = None
        self._class_names: List[str] = []
        self._palette: List[tuple]   = []
        self._load(model_path, model_type)

    def _load(self, model_path: str, model_type: str) -> None:
        from ultralytics import YOLO, YOLOWorld
        if model_type == "world":
            self._model = YOLOWorld(model_path)
            log.info(f"YOLO-World loaded: {model_path}")
        else:
            self._model = YOLO(model_path)
            self._class_names = list(self._model.names.values())
            self._palette = color_palette(max(len(self._class_names), 601))
            log.info(f"YOLOv8 loaded: {model_path} | {len(self._class_names)} classes")

    def set_world_classes(self, classes: List[str]) -> None:
        """YOLO-World only: set target class names via text prompt."""
        if self.model_type != "world":
            raise RuntimeError("set_world_classes() only works with YOLO-World model")
        self._model.set_classes(classes)
        self._class_names = classes
        self._palette = color_palette(max(len(classes), 1))
        log.info(f"YOLO-World classes set: {classes}")

    def detect(
        self,
        bgr_image: np.ndarray,
        confidence: Optional[float] = None,
        iou: Optional[float] = None,
    ) -> List[Detection]:
        """
        Run inference. Confidence and iou can be overridden per-call
        without mutating the cached detector instance.
        """
        conf    = confidence if confidence is not None else self.confidence
        iou_val = iou        if iou        is not None else self.iou

        results = self._model.predict(
            source=bgr_image,
            conf=conf,
            iou=iou_val,
            device=self.device,
            verbose=False,
        )
        detections: List[Detection] = []
        if not results or results[0].boxes is None:
            return detections

        for box in results[0].boxes:
            cls_id   = int(box.cls[0])
            conf_val = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            name = (
                self._class_names[cls_id]
                if cls_id < len(self._class_names)
                else f"class_{cls_id}"
            )
            detections.append(Detection(
                class_id=cls_id,
                class_name=name,
                confidence=conf_val,
                box=(x1, y1, x2, y2),
            ))
        return detections

    def annotate(self, bgr_image: np.ndarray, detections: List[Detection]) -> np.ndarray:
        img = bgr_image.copy()
        for det in detections:
            color = self._palette[det.class_id % len(self._palette)]
            x1, y1, x2, y2 = det.box
            label = f"{det.class_name} {format_confidence(det.confidence)}"
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            label_y = max(y1, th + 8)
            cv2.rectangle(img, (x1, label_y - th - 8), (x1 + tw + 6, label_y), color, -1)
            cv2.putText(
                img, label, (x1 + 3, label_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA,
            )
        return img

    @property
    def class_names(self) -> List[str]:
        return self._class_names

    @property
    def num_classes(self) -> int:
        return len(self._class_names)
