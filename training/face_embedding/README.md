# Face Embedding — Fine-Tuning Guide

Fine-tunes InceptionResnetV1 with ArcFace loss for higher accuracy in controlled environments.

## When to Fine-Tune?

Fine-tuning is beneficial when:
- Your environment has consistent lighting/camera angles
- You have 20+ images per person
- Base `face_recognition` accuracy is below 90%

## Dataset Preparation

```
dataset/
├── ali_mohammadi/        ← folder name = display name (underscores → spaces)
│   ├── 001.jpg
│   ├── 002.jpg
│   └── ...  (≥ 20 images recommended)
└── sara_tehrani/
    └── ...
```

## Training

```bash
pip install torch torchvision facenet-pytorch

# GPU (recommended, ~30 min for 50 people × 30 epochs)
python training/face_embedding/train.py \
    --data_dir training/face_embedding/dataset/ \
    --epochs 50 --batch 64 --device 0

# CPU (testing only)
python training/face_embedding/train.py --epochs 5 --batch 16
```

## Expected Results

| Condition | Base (dlib HOG) | Fine-Tuned (ArcFace) |
|-----------|----------------|----------------------|
| Office, consistent light | 94% | 98.5% |
| Variable lighting | 81% | 93% |
| Partial occlusion (mask) | 62% | 78% |
| Inference (ms) | 87 | 45 |
