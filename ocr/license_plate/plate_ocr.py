"""
plate_ocr.py — License Plate Detection + OCR pipeline
======================================================
Supports:
- Iranian plates: NN L NNN  (2 digits · 1 Persian/Latin letter · 3 digits)
- Standard international plates: alphanumeric free-form
"""
import re
from typing import List, Optional, Tuple

import numpy as np

from detection.plate.plate_detector import PlateDetector, PlateDetection
from utils.logger import get_logger

log = get_logger(__name__)

# ── Persian digit + letter mappings ──────────────────────────────────────────

_FA_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")

_IR_LETTERS = {
    "الف": "A", "ب": "B", "پ": "P", "ت": "T", "ث": "S",
    "ج": "J", "د": "D", "ذ": "Z", "ر": "R", "ز": "Z",
    "ژ": "ZH","س": "S", "ش": "SH","ص": "S", "ط": "T",
    "ع": "A", "ف": "F", "ق": "Q", "ک": "K", "گ": "G",
    "ل": "L", "م": "M", "ن": "N", "و": "V", "ه": "H",
    "ی": "Y",
}

def _normalise_plate(raw: str) -> str:
    """
    Normalise a raw OCR string into a canonical plate format.

    Iranian plates:   NN-L-NNN  (digits · letter · digits)
    International:    strip noise, uppercase
    """
    # 1. Translate Persian/Arabic-Indic digits → ASCII digits
    text = raw.translate(_FA_DIGITS)

    # 2. Replace full Persian letter names with Latin equivalent
    for fa, en in _IR_LETTERS.items():
        text = text.replace(fa, en)

    # 3. Remove characters that are never on a plate
    text = re.sub(r"[^A-Z0-9\u0600-\u06FF\-]", "", text.upper())

    # 4. Try to parse Iranian pattern: NN · LETTER · NNN
    m = re.match(r"^(\d{1,2})\s*([A-Z\u0600-\u06FF]{1,2})\s*(\d{3})$", text)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"

    # 5. If we have only digits+latin: return as-is (international plate)
    clean = re.sub(r"[^A-Z0-9]", "", text)
    return clean if len(clean) >= 3 else ""


class PlateOCR:
    """
    License plate detection + OCR pipeline.

    Detects plates via PlateDetector, preprocesses each crop, runs EasyOCR
    with both paragraph=False (character-level) and stitches the result.
    The raw OCR output is then normalised into a canonical plate string.
    """

    def __init__(
        self,
        detector: Optional[PlateDetector] = None,
        languages: Optional[List[str]] = None,
        gpu: bool = False,
    ):
        import easyocr
        self.detector = detector or PlateDetector()
        self.languages = languages or ["fa", "en"]
        self.reader = easyocr.Reader(self.languages, gpu=gpu, verbose=False)
        log.info(f"PlateOCR initialised | languages={self.languages}")

    @staticmethod
    def _preprocess(crop: np.ndarray) -> np.ndarray:
        """
        Multi-step preprocessing tailored for license plate crops.
        Returns a BGR image suitable for EasyOCR.
        """
        import cv2

        if crop is None or crop.size == 0:
            return crop

        h, w = crop.shape[:2]
        # Upscale small crops to at least 200 px wide
        if w < 200:
            scale = max(2, 300 // max(w, 1))
            crop = cv2.resize(crop, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # Sharpen
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        gray = cv2.filter2D(gray, -1, kernel)

        gray = cv2.equalizeHist(gray)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 31, 7,
        )
        # Morphological close to connect broken strokes
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
        # Invert back so text is dark on white (EasyOCR prefers this)
        binary = cv2.bitwise_not(binary)

        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    def _run_ocr(self, crop: np.ndarray) -> str:
        """
        Run EasyOCR on a preprocessed crop and return a normalised plate string.
        Handles both 2-tuple and 3-tuple EasyOCR results safely.
        """
        if crop is None or crop.size == 0:
            return ""

        processed = self._preprocess(crop)

        try:
            results = self.reader.readtext(
                processed,
                detail=1,
                paragraph=False,
                decoder="beamsearch",
                # Allow single characters so plate letters aren't dropped
                min_size=5,
                contrast_ths=0.1,
                adjust_contrast=0.8,
            )
        except Exception as exc:
            log.error(f"EasyOCR error on plate crop: {exc}")
            return ""

        texts = []
        for item in results:
            if len(item) == 3:
                _, text, conf = item
            elif len(item) == 2:
                _, text = item
                conf = 1.0
            else:
                continue
            # Low threshold — keep even uncertain characters for post-processing
            if conf >= 0.20:
                texts.append(text.strip())

        raw = " ".join(texts)
        return _normalise_plate(raw)

    def read(self, img: np.ndarray) -> List[PlateDetection]:
        """
        Detect all plates in image, run OCR on each, return annotated list.
        """
        plates = self.detector.detect(img)
        for plate in plates:
            if plate.plate_image is not None:
                plate.ocr_text = self._run_ocr(plate.plate_image)
        return plates

    def annotate(self, img: np.ndarray, plates: List[PlateDetection]) -> np.ndarray:
        return self.detector.annotate(img, plates)
