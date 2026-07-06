from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import cv2

from utils.logger import get_logger

log = get_logger(__name__)


@dataclass(eq=False)   # ndarray fields break default __eq__; disable it
class PlateDetection:
    box: Tuple[int, int, int, int]
    plate_image: np.ndarray
    ocr_text: str = ""
    confidence: float = 0.0


class PlateDetector:
    """
    License plate detector using contour-based approach + optional YOLO plate model.
    Falls back to edge-detection heuristics when no dedicated model is present.
    """

    def __init__(self, model_path: Optional[str] = None, confidence: float = 0.6):
        self.model_path = model_path
        self.confidence = confidence
        self._yolo = None

        if model_path:
            try:
                from ultralytics import YOLO
                self._yolo = YOLO(model_path)
                log.info(f"Plate YOLO model loaded: {model_path}")
            except Exception as e:
                log.warning(f"Could not load plate YOLO model: {e}. Using heuristic fallback.")

    def detect(self, bgr_image: np.ndarray) -> List[PlateDetection]:
        if self._yolo:
            return self._yolo_detect(bgr_image)
        return self._heuristic_detect(bgr_image)

    def _yolo_detect(self, bgr_image: np.ndarray) -> List[PlateDetection]:
        results = self._yolo.predict(source=bgr_image, conf=self.confidence, verbose=False)
        plates = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            crop = bgr_image[y1:y2, x1:x2]
            plates.append(PlateDetection(box=(x1, y1, x2, y2), plate_image=crop, confidence=conf))
        return plates

    def _heuristic_detect(self, bgr_image: np.ndarray) -> List[PlateDetection]:
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        blur = cv2.bilateralFilter(gray, 11, 17, 17)
        edges = cv2.Canny(blur, 30, 200)
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]

        plates = []
        seen_boxes = []
        for cnt in contours:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.018 * peri, True)

            # Iranian plates may not produce a perfect quadrilateral due to
            # perspective distortion — accept 3–6 vertex approximations.
            if not (3 <= len(approx) <= 6):
                continue

            x, y, w, h = cv2.boundingRect(approx)
            aspect = w / max(h, 1)

            # Typical license plate aspect ratio: 2.0–6.5; min width 60px
            if not (2.0 < aspect < 6.5 and w > 60):
                continue

            # Suppress overlapping detections
            overlap = False
            for bx, by, bw, bh in seen_boxes:
                ix = max(0, min(x + w, bx + bw) - max(x, bx))
                iy = max(0, min(y + h, by + bh) - max(y, by))
                if ix * iy > 0.5 * min(w * h, bw * bh):
                    overlap = True
                    break
            if overlap:
                continue

            crop = bgr_image[y:y + h, x:x + w]
            plates.append(PlateDetection(box=(x, y, x + w, y + h), plate_image=crop, confidence=0.7))
            seen_boxes.append((x, y, w, h))

            if len(plates) >= 3:
                break

        return plates

    def annotate(self, bgr_image: np.ndarray, plates: List[PlateDetection]) -> np.ndarray:
        img = bgr_image.copy()
        for p in plates:
            x1, y1, x2, y2 = p.box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 200), 2)
            if p.ocr_text:
                # Clamp label above box; if near top edge, draw below instead
                label_y = y1 - 10 if y1 > 20 else y2 + 20
                cv2.putText(
                    img, p.ocr_text, (x1, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 200), 2, cv2.LINE_AA,
                )
        return img
