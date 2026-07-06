"""
merge_with_coco.py — Merge custom classes with COCO classes
============================================================
Creates a merged model that detects:
  - All 80 COCO classes  (person, car, laptop, apple, etc.)
  - All 37 custom classes (padlock, key, dice, etc.)
= 117 total classes

This is the RECOMMENDED approach for production — one model, everything detected.

Usage:
    # After training custom detector:
    python training/custom_detector/scripts/merge_with_coco.py \
        --custom_weights models/neuralens_custom_best.pt \
        --output models/neuralens_full.pt
"""
import argparse
import sys
from pathlib import Path
import yaml


ROOT = Path(__file__).parent.parent.parent.parent   # project root


def build_merged_yaml(output_yaml: Path) -> dict:
    """Create a merged dataset.yaml with COCO-80 + custom-37 classes."""
    coco_classes = [
        "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
        "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
        "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
        "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
        "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
        "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
        "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
        "couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
        "remote","keyboard","cell phone","microwave","oven","toaster","sink",
        "refrigerator","book","clock","vase","scissors","teddy bear","hair drier",
        "toothbrush",
    ]
    custom_classes = [
        "padlock","key","dice","pill_pack","film_reel","binoculars","money_bill",
        "money_roll","bread_loaf","newspaper","sponge","chocolate_bar","gift_box",
        "tambourine","egg","dish_soap","radio_boombox","landline_phone","fax_machine",
        "cleaning_bucket","boots","cables","card_reader","stamp","ruler","stapler",
        "tape_roll","battery","lighter","wallet","watch","glasses","pen","eraser",
        "coin","button","zipper",
    ]
    all_classes = coco_classes + custom_classes
    cfg = {
        "path": str(ROOT / "training" / "custom_detector" / "dataset_merged"),
        "train": "images/train",
        "val":   "images/val",
        "nc":    len(all_classes),
        "names": {i: name for i, name in enumerate(all_classes)},
    }
    output_yaml.write_text(yaml.dump(cfg, default_flow_style=False, allow_unicode=True))
    print(f"Merged dataset.yaml written: {output_yaml}")
    print(f"  Total classes: {len(all_classes)} (80 COCO + {len(custom_classes)} custom)")
    return cfg


def retrain_merged(args):
    """
    The cleanest approach: retrain a fresh YOLOv8 on merged dataset.
    Requires both COCO and custom images in dataset_merged/.
    """
    from ultralytics import YOLO

    merged_yaml = ROOT / "training" / "custom_detector" / "dataset_merged.yaml"
    build_merged_yaml(merged_yaml)

    model = YOLO(args.base_model)
    print(f"\nRetraining on merged dataset ({args.nc} classes)...")
    model.train(
        data=str(merged_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=640,
        device=args.device,
        project=str(ROOT / "training" / "custom_detector" / "runs"),
        name="neuralens_merged",
        patience=30,
        save=True,
        plots=True,
    )

    best = ROOT / "training/custom_detector/runs/train/neuralens_merged/weights/best.pt"
    dest = ROOT / "models" / "neuralens_full.pt"
    if best.exists():
        import shutil
        shutil.copy2(best, dest)
        print(f"\n✅ Merged model saved: {dest}")
        _print_usage(dest)


def _print_usage(weights_path: Path):
    print(f"""
── How to use the merged model ─────────────────────
Update config/config.yaml:

  yolo:
    model_path: '{weights_path}'

Then restart NeuraLens:
  python run.py

The tracker and detection pages will automatically
use the new model with all {80+37} classes.
────────────────────────────────────────────────────
""")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build merged COCO+custom model")
    p.add_argument("--base_model", default="yolov8n.pt")
    p.add_argument("--epochs",     type=int, default=100)
    p.add_argument("--batch",      type=int, default=16)
    p.add_argument("--device",     default="cpu")
    p.add_argument("--nc",         type=int, default=117,
                   help="Total class count (80 COCO + 37 custom)")
    args = p.parse_args()
    retrain_merged(args)
