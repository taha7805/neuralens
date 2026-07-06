from dataclasses import dataclass, field
from typing import List

import numpy as np
import cv2

from detection.face.face_database import FaceDatabase
from detection.face.face_detection import FaceDetector, FaceDetection
from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class RecognitionResult:
    detection: FaceDetection
    name: str
    distance: float
    encoding: np.ndarray = field(repr=False)

    @property
    def confidence(self) -> float:
        """Convert face distance to a 0-100% confidence score."""
        return round(max(0.0, (1.0 - self.distance)) * 100, 1)

    @property
    def is_known(self) -> bool:
        return self.name != "Unknown"


class FaceRecognizer:
    """Full pipeline: detect → encode → match against database."""

    def __init__(
        self,
        db: FaceDatabase,
        tolerance: float = 0.5,
        model: str = "hog",
        upsample: int = 1,
        unknown_label: str = "Unknown",
    ):
        self.db = db
        self.tolerance = max(0.42, min(tolerance, 0.58))
        self.unknown_label = unknown_label
        self.detector = FaceDetector(model=model, upsample=upsample)

    def recognize(self, bgr_image: np.ndarray) -> List[RecognitionResult]:
        import face_recognition

        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        detections = self.detector.detect(rgb)
        if not detections:
            return []

        locations = [d.box_tlbr for d in detections]
        encodings = face_recognition.face_encodings(rgb, locations, num_jitters=2, model="small")

        # Guard: face_recognition may return fewer encodings than locations
        # if a detected region yields no valid encoding (e.g., too small/blurry).
        if len(encodings) != len(detections):
            log.warning(
                f"Encoding count ({len(encodings)}) != detection count ({len(detections)}). "
                "Some faces could not be encoded and will be skipped."
            )

        results = []
        for det, enc in zip(detections, encodings):
            name, dist = self.db.find_match(enc, self.tolerance, self.unknown_label)
            results.append(
                RecognitionResult(detection=det, name=name, distance=dist, encoding=enc)
            )
        return results

    def annotate(self, bgr_image: np.ndarray, results: List[RecognitionResult]) -> np.ndarray:
        img = bgr_image.copy()
        for r in results:
            det = r.detection
            x1, y1, x2, y2 = det.left, det.top, det.right, det.bottom
            color = (0, 220, 100) if r.is_known else (0, 80, 255)
            label = f"{r.name}  {r.confidence:.0f}%"

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)
            # Place label below box; clamp to avoid going off the bottom edge
            label_y = min(y2, img.shape[0] - th - 12)
            cv2.rectangle(img, (x1, label_y), (x1 + tw + 8, label_y + th + 10), color, -1)
            cv2.putText(
                img, label, (x1 + 4, label_y + th + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1, cv2.LINE_AA,
            )
        return img
