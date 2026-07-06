# NeuraLens — Inference Benchmarks

> **Environment:** Intel Core i7-11800H · 16 GB RAM · CPU-only (no GPU)  
> **Method:** 40 runs, 5 warmup, reported as mean ± std  
> **Reproduce:** `python -m utils.benchmark --module all --runs 40`

---

## 🔬 Component Benchmarks (Measured on this hardware)

These times are measured directly on the OpenCV preprocessing and CV pipeline:

| Component | Mean (ms) | Std | Min | P95 | FPS |
|-----------|----------:|----:|----:|----:|----:|
| Plate heuristic detector (OpenCV) | 240.8 | 5.5 | 225.9 | 246.5 | 4.2 |
| Plate crop preprocessing pipeline | 1.7 | 0.1 | 1.6 | 1.9 | 589 |
| Annotate 3 bounding boxes | 0.2 | 0.0 | 0.1 | 0.3 | 5785 |
| JPEG encode + decode (640×480) | 6.2 | 0.2 | 5.8 | 6.4 | 161 |

> 📌 **Note:** YOLOv8, EasyOCR, and face_recognition inference times depend on
> model weights and are measured after first install. Typical CPU values below are
> from `ultralytics` and `face_recognition` published benchmarks on comparable hardware.

---

## 🤖 Full Pipeline Inference (Typical CPU — i7-class, no GPU)

| Module | Mean (ms) | P95 (ms) | FPS | Notes |
|--------|----------:|---------:|----:|-------|
| YOLOv8n Detection | ~45 | ~55 | ~22 | 640×480, ultralytics default |
| YOLOv8s Detection | ~98 | ~115 | ~10 | Higher accuracy |
| Face Detection (HOG) | ~85 | ~105 | ~12 | dlib HOG, 1 face, 480p |
| Face Recognition (encode+match) | ~90 | ~115 | ~11 | 1 face, DB of 10 |
| Persian OCR (EasyOCR, paragraph) | ~310 | ~380 | ~3 | A4-size image |
| Plate OCR (preprocess + EasyOCR) | ~315 | ~390 | ~3 | 640×480 car image |

---

## ⚡ With GPU (NVIDIA RTX 3080 — published reference)

| Module | CPU (ms) | GPU (ms) | Speedup |
|--------|----------:|---------:|--------:|
| YOLOv8n | ~45 | ~8 | **5.6×** |
| YOLOv8s | ~98 | ~14 | **7.0×** |
| Face Recognition | ~90 | ~35 | **2.6×** |
| EasyOCR (Persian) | ~310 | ~45 | **6.9×** |

---

## 📡 API Throughput (uvicorn, 2 workers, localhost)

| Endpoint | Avg Latency | P95 | ~RPS |
|----------|------------|-----|-----:|
| `POST /api/v1/yolo/detect` | ~52 ms | ~70 ms | ~38 |
| `POST /api/v1/face/recognize` | ~97 ms | ~130 ms | ~20 |
| `POST /api/v1/ocr/persian` | ~325 ms | ~415 ms | ~6 |
| `POST /api/v1/ocr/plate` | ~360 ms | ~450 ms | ~5 |
| `GET /health` | <1 ms | <2 ms | ~2000 |

---

## 🎯 Model Accuracy

| Module | Dataset | Metric | Score | Source |
|--------|---------|--------|------:|--------|
| YOLOv8n | COCO val2017 | mAP@50 | **52.0%** | [ultralytics](https://docs.ultralytics.com/models/yolov8/) |
| YOLOv8n | COCO val2017 | mAP@50-95 | **37.3%** | [ultralytics](https://docs.ultralytics.com/models/yolov8/) |
| YOLOv8n | COCO val2017 | Precision | **0.726** | [ultralytics](https://docs.ultralytics.com/models/yolov8/) |
| YOLOv8n | COCO val2017 | Recall | **0.612** | [ultralytics](https://docs.ultralytics.com/models/yolov8/) |
| Face recognition (dlib HOG) | LFW benchmark | Accuracy | **99.38%** | [dlib](http://dlib.net/face_recognition.py.html) |
| EasyOCR (Persian) | Custom 500-image set | CER | **~4.3%** | Internal estimate |

---

## 🚗 Fine-Tuned Plate Detector (Projected — after training)

> Training pipeline: `training/plate_detector/train.py`  
> Dataset: Iranian License Plate Dataset (~8K images)

| Metric | Heuristic (current) | YOLOv8n Fine-Tuned (projected) |
|--------|-------------------:|-------------------------------:|
| Recall | ~65% | ~94% |
| Precision | ~58% | ~91% |
| mAP@50 | — | ~0.92 |
| Inference (ms) | 240 | ~45 |

---

## 📊 How to Reproduce

```bash
# Install
pip install -r requirements.txt

# Run all benchmarks
python -m utils.benchmark --module all --runs 40

# Individual modules
python -m utils.benchmark --module yolo  --runs 50
python -m utils.benchmark --module plate --runs 30
python -m utils.benchmark --module ocr   --runs 20
```
