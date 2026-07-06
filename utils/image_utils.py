import base64
import io
from typing import Tuple, Optional

import cv2
import numpy as np
from PIL import Image

from utils.logger import get_logger

log = get_logger(__name__)


def read_image_from_bytes(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes.")
    return img


def pil_to_cv2(pil_img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)


def cv2_to_pil(cv2_img: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB))


def cv2_to_base64(img: np.ndarray, ext: str = ".jpg") -> str:
    success, buffer = cv2.imencode(ext, img)
    if not success:
        raise RuntimeError("Failed to encode image to base64.")
    return base64.b64encode(buffer).decode("utf-8")


def base64_to_cv2(b64_str: str) -> np.ndarray:
    data = base64.b64decode(b64_str)
    return read_image_from_bytes(data)


def resize_with_aspect(
    img: np.ndarray, max_width: int = 1280, max_height: int = 720
) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(max_width / w, max_height / h, 1.0)
    if scale == 1.0:
        return img
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def draw_bbox(
    img: np.ndarray,
    box: Tuple[int, int, int, int],
    label: str = "",
    color: Tuple[int, int, int] = (0, 255, 120),
    thickness: int = 2,
) -> np.ndarray:
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            img, label, (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA
        )
    return img


def streamlit_image(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
