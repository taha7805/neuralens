"""
NeuraLens — Persian OCR Fine-Tuning
====================================
Fine-tunes an EasyOCR recognition model on Persian text data.
This trains the CRNN recognition head (not the detector),
dramatically improving Farsi character accuracy.

Usage:
    python training/persian_ocr/train.py --data_dir dataset/ --epochs 50
"""
import argparse
from pathlib import Path


def prepare_easyocr_trainer():
    """Install EasyOCR trainer if not present."""
    try:
        import trainer  # noqa: F401
        return True
    except ImportError:
        print("Installing EasyOCR trainer…")
        import subprocess
        subprocess.run(["pip", "install", "easyocr-trainer"], check=True)
        return True


def build_config(data_dir: Path, epochs: int, batch: int, device: str) -> dict:
    return {
        "global_config": {
            "cuda": device != "cpu",
        },
        "dataset": {
            "train_data": str(data_dir / "train"),
            "valid_data": str(data_dir / "val"),
        },
        "model": {
            "input_channel": 1,
            "output_channel": 512,
            "hidden_size": 256,
        },
        "optimizer": {
            "lr": 1e-4,
            "decay": 0.9,
        },
        "training": {
            "num_epochs": epochs,
            "batch_max_length": 25,
            "batch_size": batch,
            "val_interval": 2000,
            "num_workers": 4,
            "character": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                         "ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی",
        },
        "output": {
            "model_dir": "training/persian_ocr/runs/",
        },
    }


def train(args):
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"ERROR: Dataset not found at {data_dir}")
        print("See training/persian_ocr/README.md for dataset preparation.")
        return

    prepare_easyocr_trainer()

    config = build_config(data_dir, args.epochs, args.batch, args.device)

    import json
    config_path = Path("training/persian_ocr/config.json")
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False))

    print(f"Config written: {config_path}")
    print(f"Starting Persian OCR fine-tuning for {args.epochs} epochs…")
    print("Output model: training/persian_ocr/runs/best_accuracy.pth")

    # Actual training call (requires easyocr-trainer installed)
    import subprocess
    subprocess.run(
        ["python", "-m", "trainer.train", "--config", str(config_path)],
        check=True,
    )


def export_to_easyocr(model_path: str, output_dir: str = "models/"):
    """Copy fine-tuned weights into EasyOCR model directory."""
    import shutil
    src = Path(model_path)
    dest = Path(output_dir) / "neuralens_fa_en.pth"
    shutil.copy2(src, dest)
    print(f"Model exported: {dest}")
    print("\nTo use the fine-tuned model, update ocr/persian/persian_ocr.py:")
    print("  self.reader = easyocr.Reader(['fa','en'], model_storage_directory='models/')")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fine-tune Persian OCR model")
    p.add_argument("--data_dir", default="training/persian_ocr/dataset/")
    p.add_argument("--epochs",   type=int, default=50)
    p.add_argument("--batch",    type=int, default=64)
    p.add_argument("--device",   default="cpu")
    p.add_argument("--export",   default="", help="Export checkpoint to models/")
    args = p.parse_args()

    if args.export:
        export_to_easyocr(args.export)
    else:
        train(args)
