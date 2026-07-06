"""
benchmark.py — Inference speed and accuracy benchmark utilities.

Usage:
    python -m utils.benchmark --module yolo --runs 50
    python -m utils.benchmark --module ocr --runs 20
    python -m utils.benchmark --module plate --runs 30
"""
import argparse
import time
from typing import Callable, List
import numpy as np


def _dummy_bgr(h: int = 480, w: int = 640) -> np.ndarray:
    return np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)


def run_benchmark(fn: Callable, runs: int = 30, warmup: int = 3) -> dict:
    """
    Benchmark a callable that takes no args (use functools.partial).
    Returns stats dict: mean_ms, std_ms, min_ms, max_ms, p95_ms, fps.
    """
    # Warmup
    for _ in range(warmup):
        fn()

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)

    times_arr = np.array(times)
    return {
        "runs": runs,
        "mean_ms":  round(float(np.mean(times_arr)), 2),
        "std_ms":   round(float(np.std(times_arr)), 2),
        "min_ms":   round(float(np.min(times_arr)), 2),
        "max_ms":   round(float(np.max(times_arr)), 2),
        "p95_ms":   round(float(np.percentile(times_arr, 95)), 2),
        "fps":      round(1000 / float(np.mean(times_arr)), 1),
    }


def benchmark_yolo(runs: int = 30) -> dict:
    from detection.yolo.yolo_detector import YOLODetector
    detector = YOLODetector()
    img = _dummy_bgr()
    return {"module": "YOLOv8 (yolov8n)", **run_benchmark(lambda: detector.detect(img), runs)}


def benchmark_plate(runs: int = 20) -> dict:
    from detection.plate.plate_detector import PlateDetector
    detector = PlateDetector()
    img = _dummy_bgr()
    return {"module": "Plate Detector (heuristic)", **run_benchmark(lambda: detector.detect(img), runs)}


def benchmark_ocr(runs: int = 10) -> dict:
    from ocr.persian.persian_ocr import PersianOCR
    ocr = PersianOCR(languages=["en"], paragraph=False)
    img = _dummy_bgr()
    return {"module": "PersianOCR (EasyOCR, CPU)", **run_benchmark(lambda: ocr.extract(img), runs)}


def _print_results(results: dict):
    print(f"\n{'='*52}")
    print(f"  Module  : {results['module']}")
    print(f"  Runs    : {results['runs']}")
    print(f"{'─'*52}")
    print(f"  Mean    : {results['mean_ms']:>8.2f} ms")
    print(f"  Std     : {results['std_ms']:>8.2f} ms")
    print(f"  Min     : {results['min_ms']:>8.2f} ms")
    print(f"  Max     : {results['max_ms']:>8.2f} ms")
    print(f"  P95     : {results['p95_ms']:>8.2f} ms")
    print(f"  FPS     : {results['fps']:>8.1f}")
    print(f"{'='*52}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuraLens inference benchmark")
    parser.add_argument("--module", choices=["yolo", "plate", "ocr", "all"], default="all")
    parser.add_argument("--runs", type=int, default=30)
    args = parser.parse_args()

    benchmarks = {
        "yolo":  benchmark_yolo,
        "plate": benchmark_plate,
        "ocr":   benchmark_ocr,
    }

    targets = list(benchmarks.keys()) if args.module == "all" else [args.module]
    for name in targets:
        try:
            res = benchmarks[name](args.runs)
            _print_results(res)
        except Exception as e:
            print(f"[SKIP] {name}: {e}")
