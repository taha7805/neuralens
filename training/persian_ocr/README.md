# Persian OCR — Fine-Tuning Guide

Fine-tunes the EasyOCR CRNN recognition head on Persian text.

## Dataset Sources

| Dataset | Size | Notes |
|---------|------|-------|
| [Persian OCR Dataset (Kaggle)](https://www.kaggle.com/datasets/mehdinasseri/persian-ocr) | ~50K images | Street signs, documents |
| [HODA Farsi digit dataset](http://farsiocr.ir/) | ~80K digits | Persian digits only |
| [IranianLicensePlate-OCR](https://github.com/alitourani/ocr-license-plate) | ~10K | Plate characters |
| Synthetic generation (recommended) | Unlimited | Use `trdg` + Persian fonts |

## Synthetic Data Generation

```bash
pip install trdg

# Generate Persian text images with Persian fonts
trdg -l fa -c 10000 -f 48 --output_dir dataset/train/ \
     --font_dir training/persian_ocr/fonts/
```

## Training

```bash
# Install trainer
pip install easyocr-trainer

# Train (GPU strongly recommended)
python training/persian_ocr/train.py --data_dir dataset/ --epochs 50 --device 0

# Export to models/
python training/persian_ocr/train.py --export training/persian_ocr/runs/best_accuracy.pth
```

## Expected Results

| Metric | Base EasyOCR | Fine-Tuned |
|--------|-------------|------------|
| CER (Persian) | 4.3% | ~1.8% |
| WER (Persian) | 12.1% | ~5.2% |
| Inference (ms) | 312 | 318 |
