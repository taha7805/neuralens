"""
download_dataset.py — Auto-download training data from Open Images V7
======================================================================
Downloads images + labels for all 37 custom classes using OIDv4 toolkit.

Usage:
    pip install oidv4-tool opencv-python
    python training/custom_detector/scripts/download_dataset.py

    # Only specific classes:
    python training/custom_detector/scripts/download_dataset.py --classes padlock key dice

    # Limit images per class:
    python training/custom_detector/scripts/download_dataset.py --limit 200
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT     = Path(__file__).parent.parent
DATASET  = ROOT / "dataset"
OID_MAP  = {
    # custom class name → Open Images V7 label name
    # See: https://storage.googleapis.com/openimages/web/index.html
    "padlock":        "Padlock",
    "key":            "Key",
    "dice":           "Dice",
    "pill_pack":      "Tablet (Pharmaceutical)",
    "film_reel":      "Film",
    "binoculars":     "Binoculars",
    "money_bill":     "Banknote",
    "money_roll":     "Banknote",
    "bread_loaf":     "Bread",
    "newspaper":      "Newspaper",
    "sponge":         "Sponge",
    "chocolate_bar":  "Chocolate",
    "gift_box":       "Gift wrapping",
    "tambourine":     "Tambourine",
    "egg":            "Egg (Food)",
    "dish_soap":      "Bottle",
    "radio_boombox":  "Radio",
    "landline_phone": "Telephone",
    "fax_machine":    "Fax",
    "cleaning_bucket":"Bucket",
    "boots":          "Boot",
    "cables":         "Cable",
    "watch":          "Watch",
    "glasses":        "Glasses",
    "pen":            "Pen",
    "wallet":         "Wallet",
    "coin":           "Coin",
    "battery":        "Battery",
    "lighter":        "Lighter",
    "ruler":          "Ruler",
    "stapler":        "Stapler",
}

COCO_COMPLEMENT = [
    # These can be downloaded from COCO to supplement missing classes
    "card_reader", "tape_roll", "eraser", "button", "zipper", "stamp",
]


def check_oidv4():
    try:
        import oidv4
        return True
    except ImportError:
        print("Installing OIDv4 toolkit...")
        subprocess.run([sys.executable, "-m", "pip", "install", "oidv4-tool"], check=True)
        return True


def download_class(oid_label: str, custom_label: str, split: str, limit: int):
    """Download images + labels for one class from Open Images."""
    import oidv4

    out_dir = DATASET / "oid_raw" / split
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"  Downloading '{oid_label}' ({custom_label}) — {split} — {limit} images...")
    try:
        oidv4.download(
            dataset=str(out_dir),
            type=split,
            classes=[oid_label],
            limit=limit,
            yes=True,
        )
    except Exception as e:
        print(f"  ⚠ Failed to download '{oid_label}': {e}")
        return 0

    # Convert Open Images labels → YOLO format
    return _convert_oid_to_yolo(oid_label, custom_label, split)


def _convert_oid_to_yolo(oid_label: str, custom_label: str, split: str) -> int:
    """Convert OID bounding box CSV → YOLO txt labels."""
    import csv
    import yaml

    # Load class index from dataset.yaml
    with open(ROOT / "dataset.yaml") as f:
        import yaml as _yaml
        cfg = _yaml.safe_load(f)
    names = cfg["names"]
    cls_idx = next((k for k, v in names.items() if v == custom_label), None)
    if cls_idx is None:
        print(f"  ⚠ Class '{custom_label}' not in dataset.yaml")
        return 0

    oid_label_dir = DATASET / "oid_raw" / split / "Dataset" / split / oid_label
    img_dir   = DATASET / "images" / split
    label_dir = DATASET / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    if not oid_label_dir.exists():
        return 0

    for img_path in oid_label_dir.glob("*.jpg"):
        label_src = oid_label_dir.parent.parent / "Label" / split / oid_label / (img_path.stem + ".txt")
        if not label_src.exists():
            continue

        # Copy image
        dest_img = img_dir / img_path.name
        shutil.copy2(img_path, dest_img)

        # Convert label: OIDv4 format → YOLO format
        # OIDv4: class_name xmin ymin xmax ymax  (normalised 0-1)
        # YOLO:  class_idx cx cy w h              (normalised 0-1)
        yolo_lines = []
        with open(label_src) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                xmin, ymin, xmax, ymax = map(float, parts[1:5])
                cx = (xmin + xmax) / 2
                cy = (ymin + ymax) / 2
                w  = xmax - xmin
                h  = ymax - ymin
                yolo_lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        if yolo_lines:
            (label_dir / (img_path.stem + ".txt")).write_text("\n".join(yolo_lines))
            count += 1

    print(f"  ✓ Converted {count} images for '{custom_label}'")
    return count


def verify_dataset():
    total = {"train": 0, "val": 0}
    for split in ("train", "val"):
        imgs = list((DATASET / "images" / split).glob("*.jpg"))
        total[split] = len(imgs)
        print(f"  {split}: {len(imgs)} images")
    return total


def main():
    p = argparse.ArgumentParser(description="Download custom detector dataset from Open Images V7")
    p.add_argument("--classes", nargs="+", default=list(OID_MAP.keys()),
                   help="Classes to download (default: all 37)")
    p.add_argument("--limit",   type=int,  default=300,
                   help="Max images per class per split (default: 300)")
    p.add_argument("--val_ratio", type=float, default=0.15,
                   help="Fraction of images to use for validation (default: 0.15)")
    p.add_argument("--verify",  action="store_true",
                   help="Only verify existing dataset, don't download")
    args = p.parse_args()

    if args.verify:
        print("\n── Dataset status ──────────────────────────────")
        verify_dataset()
        return

    check_oidv4()

    classes_to_dl = {k: v for k, v in OID_MAP.items() if k in args.classes}
    print(f"\n── Downloading {len(classes_to_dl)} classes, {args.limit} images each ──")
    print(f"   Total images target: ~{len(classes_to_dl) * args.limit * 2} "
          f"(train + val)")

    total_downloaded = 0
    for custom_label, oid_label in classes_to_dl.items():
        n_train = download_class(oid_label, custom_label, "train",
                                 int(args.limit * (1 - args.val_ratio)))
        n_val   = download_class(oid_label, custom_label, "val",
                                 int(args.limit * args.val_ratio))
        total_downloaded += n_train + n_val

    print(f"\n── Download complete ───────────────────────────")
    print(f"   Total images: {total_downloaded}")
    verify_dataset()

    print(f"\n── Next step: train the model ──────────────────")
    print(f"   python training/custom_detector/train.py --epochs 80 --device 0")


if __name__ == "__main__":
    main()
