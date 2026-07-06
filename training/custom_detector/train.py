"""
NeuraLens — Custom Object Detector Training
============================================
Fine-tunes YOLOv8 on 37 everyday objects NOT in COCO-80.

Quick start:
    # 1. Put images in dataset/images/train/ and dataset/images/val/
    # 2. Put YOLO labels in dataset/labels/train/ and dataset/labels/val/
    # 3. Run:
    python training/custom_detector/train.py

    # Or with options:
    python training/custom_detector/train.py --model yolov8s --epochs 100 --batch 16

    # Resume interrupted training:
    python training/custom_detector/train.py --resume

Dataset sources (free, no login needed):
    - Open Images V7:  https://storage.googleapis.com/openimages/web/index.html
    - Roboflow Universe: https://universe.roboflow.com  (search each class)
    - OIDv4 toolkit:   https://github.com/EscVM/OIDv4_ToolKit
    See: training/custom_detector/scripts/download_dataset.py
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).parent


def _count_dataset() -> dict:
    """Return counts of images/labels in train and val splits."""
    counts = {}
    ds = ROOT / "dataset"
    for split in ("train", "val"):
        imgs = list((ds / "images" / split).glob("*.jpg")) + \
               list((ds / "images" / split).glob("*.png"))
        lbls = list((ds / "labels" / split).glob("*.txt"))
        counts[split] = {"images": len(imgs), "labels": len(lbls)}
    return counts


def _validate_dataset() -> bool:
    counts = _count_dataset()
    ok = True
    for split, c in counts.items():
        print(f"  {split:5s}: {c['images']:4d} images, {c['labels']:4d} labels")
        if c["images"] == 0:
            print(f"  ⚠ No images in {split} split!")
            ok = False
        if c["images"] != c["labels"]:
            print(f"  ⚠ Image/label count mismatch in {split}!")
    return ok


def train(args):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    dataset_yaml = ROOT / "dataset.yaml"
    if not dataset_yaml.exists():
        print(f"ERROR: {dataset_yaml} not found.")
        sys.exit(1)

    print("\n── Dataset validation ──────────────────────────")
    if not _validate_dataset():
        print("\nRun the download script first:")
        print("  python training/custom_detector/scripts/download_dataset.py")
        sys.exit(1)

    # Pick starting weights
    weights_map = {
        "yolov8n": "yolov8n.pt",   # fastest, least accurate
        "yolov8s": "yolov8s.pt",   # good balance
        "yolov8m": "yolov8m.pt",   # more accurate, slower
    }
    if args.resume:
        last_ckpt = ROOT / "runs" / "train" / "neuralens_custom" / "weights" / "last.pt"
        if not last_ckpt.exists():
            print(f"ERROR: No checkpoint to resume from at {last_ckpt}")
            sys.exit(1)
        weights = str(last_ckpt)
        print(f"\n── Resuming from {weights}")
    else:
        weights = weights_map.get(args.model, "yolov8n.pt")
        print(f"\n── Starting from pretrained {weights}")

    model = YOLO(weights)

    print(f"\n── Training config ─────────────────────────────")
    print(f"  Model   : {args.model}")
    print(f"  Epochs  : {args.epochs}")
    print(f"  Batch   : {args.batch}")
    print(f"  Image   : {args.imgsz}px")
    print(f"  Device  : {args.device}")
    print(f"  Dataset : {dataset_yaml}")
    print(f"────────────────────────────────────────────────\n")

    results = model.train(
        data=str(dataset_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=str(ROOT / "runs"),
        name="neuralens_custom",
        exist_ok=args.resume,
        resume=args.resume,
        patience=25,
        save=True,
        save_period=10,
        val=True,
        plots=True,
        # Augmentation — important for diverse real-world detection
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.1,
    )

    best = ROOT / "runs" / "train" / "neuralens_custom" / "weights" / "best.pt"
    dest = Path("models/neuralens_custom_best.pt")
    if best.exists():
        shutil.copy2(best, dest)
        print(f"\n✅ Training complete!")
        print(f"   Best weights copied to: {dest}")
        print(f"\n   To use in NeuraLens, update config/config.yaml:")
        print(f"   yolo:")
        print(f"     model_path: 'models/neuralens_custom_best.pt'")
        print(f"\n   Or run evaluation:")
        print(f"   python training/custom_detector/train.py --eval")
    else:
        print(f"\n⚠ Training finished but best.pt not found at {best}")


def evaluate(args):
    from ultralytics import YOLO
    weights = args.weights or str(
        ROOT / "runs" / "train" / "neuralens_custom" / "weights" / "best.pt"
    )
    if not Path(weights).exists():
        print(f"ERROR: Weights not found: {weights}")
        sys.exit(1)

    model = YOLO(weights)
    metrics = model.val(
        data=str(ROOT / "dataset.yaml"),
        imgsz=args.imgsz,
        device=args.device,
        plots=True,
    )

    print(f"\n── Evaluation Results ──────────────────────────")
    print(f"  mAP@50:    {metrics.box.map50:.4f}  ({metrics.box.map50*100:.1f}%)")
    print(f"  mAP@50-95: {metrics.box.map:.4f}  ({metrics.box.map*100:.1f}%)")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall:    {metrics.box.mr:.4f}")
    print(f"────────────────────────────────────────────────")


def export(args):
    """Export to ONNX / TFLite for deployment."""
    from ultralytics import YOLO
    weights = args.weights or "models/neuralens_custom_best.pt"
    model = YOLO(weights)
    model.export(format=args.format, imgsz=args.imgsz, optimize=True)
    print(f"\n✅ Exported to {args.format} format.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="NeuraLens custom object detector training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model",   default="yolov8n",
                   choices=["yolov8n","yolov8s","yolov8m"],
                   help="Base model size (default: yolov8n)")
    p.add_argument("--epochs",  type=int,   default=80)
    p.add_argument("--batch",   type=int,   default=16)
    p.add_argument("--imgsz",   type=int,   default=640)
    p.add_argument("--device",  default="cpu",
                   help="cpu / 0 / 0,1  (GPU index for CUDA)")
    p.add_argument("--resume",  action="store_true",
                   help="Resume from last checkpoint")
    p.add_argument("--eval",    action="store_true",
                   help="Evaluate existing weights only")
    p.add_argument("--export",  action="store_true",
                   help="Export to ONNX/TFLite")
    p.add_argument("--format",  default="onnx",
                   choices=["onnx","tflite","torchscript","coreml"],
                   help="Export format")
    p.add_argument("--weights", default="",
                   help="Path to weights for eval/export")
    args = p.parse_args()

    if args.export:
        export(args)
    elif args.eval:
        evaluate(args)
    else:
        train(args)
