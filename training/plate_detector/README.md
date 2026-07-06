# Plate Detector — Fine-Tuning Guide

This module fine-tunes a YOLOv8n model specifically for Iranian license plate detection.

## Public Datasets

| Dataset | Plates | Source |
|---------|--------|--------|
| Iranian License Plate Dataset | ~8,000 | [Kaggle](https://www.kaggle.com/datasets/mehranmarzaghi/iranian-licence-plate-dataset) |
| AOLP (Access Control, Lane, Road) | ~2,000+ | [GitHub](https://github.com/rky0930/yolo_alpr) |
| OpenALPR benchmark | ~3,000 | [GitHub](https://github.com/openalpr/benchmark) |

## Dataset Preparation

```bash
# 1. Download and extract to dataset/
mkdir -p dataset/images/train dataset/images/val
mkdir -p dataset/labels/train dataset/labels/val

# 2. Convert annotations to YOLO format (cx cy w h normalized 0-1)
# Each image.jpg → labels/image.txt
# Line: 0 0.512 0.678 0.234 0.089
```

## Training

```bash
# GPU (recommended)
python training/plate_detector/train.py --epochs 150 --batch 32 --device 0

# CPU (slow, for testing)
python training/plate_detector/train.py --epochs 5 --batch 8

# Resume from checkpoint
python training/plate_detector/train.py --resume runs/detect/neuralens_plate/weights/last.pt
```

## Evaluation

```bash
python training/plate_detector/train.py --eval --weights runs/detect/neuralens_plate/weights/best.pt
```

## Deploy Fine-Tuned Model

```bash
cp runs/detect/neuralens_plate/weights/best.pt models/neuralens_plate_best.pt
```

Update `config/config.yaml`:
```yaml
plate:
  model_path: "models/neuralens_plate_best.pt"
```

## Expected Results (after 100 epochs on Iranian dataset)

| Metric | Baseline (heuristic) | Fine-Tuned YOLOv8n |
|--------|---------------------|---------------------|
| Recall | ~65% | ~94% |
| Precision | ~58% | ~91% |
| mAP@50 | — | ~0.92 |
| Inference | 12 ms | 45 ms |
