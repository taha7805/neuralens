# NeuraLens — Model Training

Custom model fine-tuning pipelines for higher accuracy in production.

## Available Training Modules

| Module | Script | Dataset Size | GPU Time |
|--------|--------|-------------|----------|
| 🔍 **[Custom Detector](custom_detector/)** | `custom_detector/train.py` | ~300 imgs/class × 37 | ~25min (RTX 3080) |
| 🚗 [Plate Detector](plate_detector/) | `plate_detector/train.py` | ~8K images | ~2h (RTX 3080) |
| 📝 [Persian OCR](persian_ocr/) | `persian_ocr/train.py` | ~50K crops | ~4h (RTX 3080) |
| 👤 [Face Embedding](face_embedding/) | `face_embedding/train.py` | 50+ identities × 20 imgs | ~30min (RTX 3080) |

## Quick Start

```bash
# 1. Install training deps
pip install -r requirements.txt torch torchvision facenet-pytorch easyocr-trainer

# 2. Choose a module and read its README
# 3. Prepare dataset per the README instructions
# 4. Run training

# Plate detector
python training/plate_detector/train.py --epochs 100 --device 0

# Persian OCR
python training/persian_ocr/train.py --epochs 50 --device 0

# Face embeddings
python training/face_embedding/train.py --epochs 30 --device 0
```

## After Training

Copy your fine-tuned weights to `models/` and update `config/config.yaml`:

```yaml
plate:
  model_path: "models/neuralens_plate_best.pt"
```
