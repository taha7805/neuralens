"""
NeuraLens — Custom YOLOv8 Fine-Tuning for Iranian License Plates
================================================================
Trains a YOLOv8n model specifically on Iranian plate datasets.

Dataset structure expected:
    training/plate_detector/dataset/
    ├── images/
    │   ├── train/    *.jpg
    │   └── val/      *.jpg
    └── labels/
        ├── train/    *.txt  (YOLO format: class cx cy w h)
        └── val/      *.txt

Usage:
    python training/plate_detector/train.py --epochs 100 --batch 16 --imgsz 640
    python training/plate_detector/train.py --resume runs/detect/neuralens_plate/weights/last.pt
"""
import argparse
from pathlib import Path

import yaml


def build_dataset_yaml(dataset_root: Path, output: Path) -> Path:
    """Generate dataset.yaml expected by ultralytics."""
    cfg = {
        "path": str(dataset_root.resolve()),
        "train": "images/train",
        "val":   "images/val",
        "nc":    1,
        "names": {0: "plate"},
    }
    output.write_text(yaml.dump(cfg, default_flow_style=False))
    print(f"Dataset config written: {output}")
    return output


def train(args):
    from ultralytics import YOLO

    dataset_root = Path(__file__).parent / "dataset"
    if not dataset_root.exists():
        print(f"ERROR: Dataset not found at {dataset_root}")
        print("Expected structure:")
        print("  dataset/images/train/*.jpg")
        print("  dataset/images/val/*.jpg")
        print("  dataset/labels/train/*.txt")
        print("  dataset/labels/val/*.txt")
        print("\nSee training/plate_detector/README.md for dataset sources.")
        return

    dataset_yaml = build_dataset_yaml(dataset_root, Path(__file__).parent / "dataset.yaml")

    model = YOLO(args.weights)
    results = model.train(
        data=str(dataset_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project="runs/detect",
        name="neuralens_plate",
        patience=20,
        save=True,
        save_period=10,
        resume=bool(args.resume),
        # Augmentation — helps with varied lighting and plate angles
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        perspective=0.0003,
        flipud=0.0,
        fliplr=0.0,   # plates have fixed orientation
        mosaic=0.8,
        mixup=0.1,
    )
    print(f"\nTraining complete. Best model: {results.save_dir}/weights/best.pt")
    print("Deploy: copy best.pt to models/ and update config/config.yaml:")
    print("  plate:\n    model_path: 'models/neuralens_plate_best.pt'")


def evaluate(args):
    from ultralytics import YOLO
    model = YOLO(args.weights)
    dataset_yaml = Path(__file__).parent / "dataset.yaml"
    metrics = model.val(data=str(dataset_yaml), imgsz=args.imgsz, device=args.device)
    print(f"\nmAP@50:    {metrics.box.map50:.4f}")
    print(f"mAP@50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall:    {metrics.box.mr:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train NeuraLens plate detector")
    p.add_argument("--weights",  default="yolov8n.pt", help="Starting weights")
    p.add_argument("--resume",   default="",           help="Resume from checkpoint")
    p.add_argument("--epochs",   type=int, default=100)
    p.add_argument("--batch",    type=int, default=16)
    p.add_argument("--imgsz",   type=int, default=640)
    p.add_argument("--device",   default="cpu",         help="cpu / 0 / 0,1")
    p.add_argument("--eval",     action="store_true",   help="Evaluate only")
    args = p.parse_args()

    if args.resume:
        args.weights = args.resume

    if args.eval:
        evaluate(args)
    else:
        train(args)
