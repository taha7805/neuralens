import time
import functools
from typing import Any, Callable

from utils.logger import get_logger

log = get_logger(__name__)


def timer(func: Callable) -> Callable:
    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = (time.perf_counter() - start) * 1000
        log.debug(f"{func.__qualname__} completed in {elapsed:.1f}ms")
        return result
    return wrapper


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def format_confidence(conf: float) -> str:
    return f"{conf * 100:.1f}%"


def safe_divide(numerator: float, denominator: float, fallback: float = 0.0) -> float:
    return numerator / denominator if denominator != 0 else fallback


def color_palette(n: int):
    import colorsys
    colors = []
    for i in range(n):
        hue = i / max(n, 1)
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
        colors.append((int(b * 255), int(g * 255), int(r * 255)))
    return colors
