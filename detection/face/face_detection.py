from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import cv2

from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class FaceDetection:
    top: int
    right: int
    bottom: int
    left: int

    @property
    def box_tlbr(self) -> Tuple[int, int, int, int]:
        return (self.top, self.right, self.bottom, self.left)

    @property
    def box_xyxy(self) -> Tuple[int, int, int, int]:
        return (self.left, self.top, self.right, self.bottom)


class FaceDetector:
    """Detects face locations using face_recognition (HOG/CNN)."""

    def __init__(self, model: str = "hog", upsample: int = 1):
        self.model = model
        self.upsample = upsample

    def detect(self, rgb_image: np.ndarray) -> List[FaceDetection]:
        import face_recognition
        locations = face_recognition.face_locations(
            rgb_image, number_of_times_to_upsample=self.upsample, model=self.model
        )
        return [FaceDetection(top=t, right=r, bottom=b, left=l) for t, r, b, l in locations]

    def draw(self, bgr_image: np.ndarray, detections: List[FaceDetection], labels: List[str] = None) -> np.ndarray:
        img = bgr_image.copy()
        for i, det in enumerate(detections):
            label = labels[i] if labels and i < len(labels) else ""
            x1, y1, x2, y2 = det.left, det.top, det.right, det.bottom
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 255), 2)
            if label:
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)
                cv2.rectangle(img, (x1, y2), (x1 + tw + 6, y2 + th + 8), (0, 200, 255), -1)
                cv2.putText(img, label, (x1 + 3, y2 + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1, cv2.LINE_AA)
        return img
