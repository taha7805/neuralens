"""
annotate_tool.py — Quick OpenCV annotation helper
==================================================
If you have images WITHOUT labels, use this to draw bounding boxes manually.
Saves YOLO-format .txt label files automatically.

Usage:
    python training/custom_detector/scripts/annotate_tool.py \
        --images training/custom_detector/dataset/images/train/ \
        --class_id 0   (0=padlock, 1=key, ... see dataset.yaml)

Controls:
    Left click + drag : draw bounding box
    S                 : save and next image
    D                 : skip (no annotation)
    Q                 : quit
    Z                 : undo last box
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent.parent.parent


def load_class_names() -> dict:
    import yaml
    cfg_path = ROOT / "training" / "custom_detector" / "dataset.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    return cfg.get("names", {})


def annotate(images_dir: Path, class_id: int, label_dir: Path):
    class_names = load_class_names()
    class_name = class_names.get(class_id, str(class_id))

    images = sorted(
        list(images_dir.glob("*.jpg")) +
        list(images_dir.glob("*.jpeg")) +
        list(images_dir.glob("*.png"))
    )
    # Skip already-annotated
    images = [img for img in images if not (label_dir / (img.stem + ".txt")).exists()]

    if not images:
        print("No unannotated images found.")
        return

    print(f"Annotating {len(images)} images as class {class_id} ({class_name})")
    print("Controls: drag=draw box | S=save+next | D=skip | Z=undo | Q=quit")

    drawing = False
    start_x = start_y = 0
    boxes = []
    img_display = None
    img_orig    = None

    def mouse_callback(event, x, y, flags, param):
        nonlocal drawing, start_x, start_y, img_display

        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            start_x, start_y = x, y

        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            img_display = img_orig.copy()
            for b in boxes:
                cv2.rectangle(img_display, b[:2], b[2:4], (0, 255, 0), 2)
            cv2.rectangle(img_display, (start_x, start_y), (x, y), (0, 120, 255), 2)

        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            if abs(x - start_x) > 5 and abs(y - start_y) > 5:
                boxes.append((
                    min(start_x, x), min(start_y, y),
                    max(start_x, x), max(start_y, y),
                ))
            img_display = img_orig.copy()
            for b in boxes:
                cv2.rectangle(img_display, b[:2], b[2:4], (0, 255, 0), 2)

    cv2.namedWindow("Annotator", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Annotator", mouse_callback)

    for img_path in images:
        boxes.clear()
        img_orig    = cv2.imread(str(img_path))
        img_display = img_orig.copy()
        h, w        = img_orig.shape[:2]

        print(f"\n  {img_path.name}  ({w}×{h})")

        while True:
            display = img_display.copy()
            info = f"Class: {class_id} ({class_name}) | Boxes: {len(boxes)} | S=save D=skip Z=undo Q=quit"
            cv2.putText(display, info, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)
            cv2.imshow("Annotator", display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):
                # Save YOLO labels
                label_path = label_dir / (img_path.stem + ".txt")
                lines = []
                for bx1, by1, bx2, by2 in boxes:
                    cx = ((bx1 + bx2) / 2) / w
                    cy = ((by1 + by2) / 2) / h
                    bw = (bx2 - bx1) / w
                    bh = (by2 - by1) / h
                    lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                label_path.write_text("\n".join(lines))
                print(f"  ✓ Saved {len(boxes)} box(es) → {label_path.name}")
                break

            elif key == ord("d"):
                print(f"  — Skipped")
                break

            elif key == ord("z") and boxes:
                boxes.pop()
                img_display = img_orig.copy()
                for b in boxes:
                    cv2.rectangle(img_display, b[:2], b[2:4], (0, 255, 0), 2)
                print(f"  Undo — {len(boxes)} box(es) remaining")

            elif key == ord("q"):
                print("\nAnnotation stopped.")
                cv2.destroyAllWindows()
                return

    cv2.destroyAllWindows()
    print(f"\n✅ Annotation complete!")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Manual YOLO annotation tool")
    p.add_argument("--images",   required=True, help="Directory containing images")
    p.add_argument("--class_id", type=int, default=0, help="YOLO class index to annotate")
    p.add_argument("--labels",   default="", help="Output label directory (default: sibling of images/)")
    args = p.parse_args()

    images_dir = Path(args.images)
    label_dir  = Path(args.labels) if args.labels else images_dir.parent.parent / "labels" / images_dir.name
    label_dir.mkdir(parents=True, exist_ok=True)

    annotate(images_dir, args.class_id, label_dir)
