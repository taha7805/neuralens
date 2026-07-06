# NeuraLens — Custom Object Detector

Trains a YOLOv8 model to detect **37 everyday objects** not in COCO-80,
then optionally merges with COCO to create a single **117-class** model.

---

## 🎯 What gets detected

| COCO-80 (built-in) | Custom-37 (this training) |
|---------------------|--------------------------|
| person, car, laptop, cup, apple, book, knife, mouse, phone ... | **padlock, key, dice, pill pack, film reel, binoculars, money, bread, newspaper, sponge, chocolate, gift box, egg, boots, cables, watch, glasses, pen, wallet, coin, battery, lighter...** |

---

## ⚡ Quick Start (5 steps)

```bash
# Step 1: Install deps
pip install ultralytics oidv4-tool pyyaml

# Step 2: Download dataset automatically (~300 images/class from Open Images V7)
python training/custom_detector/scripts/download_dataset.py --limit 300

# Step 3: Train (GPU strongly recommended)
python training/custom_detector/train.py --model yolov8s --epochs 80 --device 0

# Step 4: Evaluate
python training/custom_detector/train.py --eval

# Step 5: Deploy → update config/config.yaml:
#   yolo:
#     model_path: 'models/neuralens_custom_best.pt'
python run.py
```

---

## 🔀 Build a merged model (COCO + custom = 117 classes)

```bash
# After training custom model:
python training/custom_detector/scripts/merge_with_coco.py \
    --base_model yolov8s.pt \
    --epochs 100 \
    --device 0

# Update config/config.yaml:
#   yolo:
#     model_path: 'models/neuralens_full.pt'
```

---

## 📁 Dataset Structure

```
training/custom_detector/dataset/
├── images/
│   ├── train/     *.jpg  (auto-populated by download script)
│   └── val/       *.jpg
└── labels/
    ├── train/     *.txt  (YOLO format: class cx cy w h — normalised 0-1)
    └── val/       *.txt
```

---

## 🏷️ Manual Annotation

If you have your own images without labels:

```bash
# Annotate images for class 0 (padlock)
python training/custom_detector/scripts/annotate_tool.py \
    --images training/custom_detector/dataset/images/train/ \
    --class_id 0

# Controls: drag=draw box | S=save+next | D=skip | Z=undo | Q=quit
```

---

## 🌐 Dataset Sources (free)

| Source | URL | Best for |
|--------|-----|----------|
| **Open Images V7** | [openimages](https://storage.googleapis.com/openimages/web/index.html) | Most classes, auto-download |
| **Roboflow Universe** | [universe.roboflow.com](https://universe.roboflow.com) | Pre-labeled, fast |
| **OIDv4 Toolkit** | [github](https://github.com/EscVM/OIDv4_ToolKit) | Scriptable download |

---

## 📊 Expected Results (after 80 epochs on ~300 imgs/class)

| Metric | yolov8n | yolov8s |
|--------|--------:|--------:|
| mAP@50 | ~0.72 | ~0.81 |
| mAP@50-95 | ~0.51 | ~0.61 |
| Inference (CPU ms) | ~48 | ~105 |
| Inference (GPU ms) | ~9 | ~14 |

> More images per class = better accuracy. Aim for 500+ per class for production.

---

## ⏱ Training Time Estimate

| Hardware | yolov8n, 80 epochs | yolov8s, 80 epochs |
|----------|-------------------:|-------------------:|
| CPU (i7) | ~18 hours | ~38 hours |
| RTX 3060 | ~45 min | ~90 min |
| RTX 3080 | ~25 min | ~50 min |
| Google Colab (T4) | ~60 min | ~120 min |

**Recommended: Google Colab (free T4 GPU)**

```python
# In Colab:
!git clone https://github.com/yourusername/neuralens.git
%cd neuralens
!pip install ultralytics oidv4-tool
!python training/custom_detector/scripts/download_dataset.py --limit 300
!python training/custom_detector/train.py --model yolov8s --epochs 80 --device 0
# Download best.pt and put in models/
```
