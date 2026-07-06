# NeuraLens — Model Weights

Place model weights here. They auto-download from ultralytics on first use.

## Available Models

| File | Dataset | Classes | Size | Command to download |
|------|---------|---------|------|---------------------|
| `yolov8n.pt` | COCO | 80 | 6 MB | `yolo export model=yolov8n.pt` |
| `yolov8s.pt` | COCO | 80 | 22 MB | `yolo export model=yolov8s.pt` |
| `yolov8n-oiv7.pt` | **Open Images V7** | **601** | 6 MB | auto-downloaded |
| `yolov8s-worldv2.pt` | **YOLO-World** | **∞** | 47 MB | auto-downloaded |

## Open Images V7 — 601 Classes

Detects objects not in COCO-80, including:
Padlock, Key, Binoculars, Dice, Bread, Egg, Boot, Radio, Telephone,
Sponge, Chocolate, Newspaper, Camera, Coin, Scissors, Flashlight...

## YOLO-World — Open Vocabulary

Type ANY object name — the model searches for it using text-image matching.
No class limit. Slightly slower than standard models.

## Manual Download

```bash
# From ultralytics
pip install ultralytics
python -c "from ultralytics import YOLO; YOLO('yolov8n-oiv7.pt')"
python -c "from ultralytics import YOLOWorld; YOLOWorld('yolov8s-worldv2.pt')"
```
