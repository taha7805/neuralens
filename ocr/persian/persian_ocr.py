from typing import List
import numpy as np

from utils.logger import get_logger

log = get_logger(__name__)


class PersianOCR:
    """
    Persian (Farsi) OCR engine using EasyOCR.
    Supports mixed Persian + English text extraction.
    """

    def __init__(self, languages: List[str] = None, gpu: bool = False, paragraph: bool = True):
        import easyocr
        self.languages = languages or ["fa", "en"]
        self.paragraph = paragraph
        self.reader = easyocr.Reader(self.languages, gpu=gpu, verbose=False)
        log.info(f"PersianOCR initialized | languages={self.languages}")

    def extract(self, image: np.ndarray) -> List[dict]:
        """
        Returns list of dicts: {text, confidence, box}

        EasyOCR behaviour:
        - paragraph=True  → returns (box, text)          — no per-region confidence
        - paragraph=False → returns (box, text, confidence)
        Both cases are handled safely.
        """
        try:
            raw = self.reader.readtext(image, paragraph=self.paragraph, detail=1)
        except Exception as e:
            log.error(f"OCR extraction error: {e}")
            return []

        results = []
        for item in raw:
            if len(item) == 3:
                box, text, conf = item
            elif len(item) == 2:
                box, text = item
                conf = 1.0   # paragraph mode — no per-region score
            else:
                log.warning(f"Unexpected EasyOCR result length {len(item)}, skipping.")
                continue

            results.append({
                "text": text,
                "confidence": round(float(conf), 3),
                "box": [list(pt) for pt in box],  # make JSON-serialisable
            })
        return results

    def extract_text_only(self, image: np.ndarray) -> str:
        return "\n".join(r["text"] for r in self.extract(image))

    def annotate(self, image: np.ndarray, results: List[dict] = None) -> np.ndarray:
        """
        Draw bounding polygons on image.
        If results is None, runs OCR first (convenient but slower).
        Prefer passing pre-computed results to avoid a double inference.
        """
        import cv2
        if results is None:
            results = self.extract(image)
        img = image.copy()
        for r in results:
            box = r["box"]
            pts = np.array(box, dtype=np.int32)
            cv2.polylines(img, [pts], isClosed=True, color=(0, 200, 120), thickness=2)
        return img
