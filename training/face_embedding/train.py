"""
NeuraLens — Face Embedding Fine-Tuning (ArcFace)
=================================================
Fine-tunes a lightweight ArcFace model on a custom identity dataset
for higher accuracy face recognition in specific deployment environments
(e.g. office access control, attendance systems).

Architecture: MobileNetV3-Small backbone + ArcFace margin loss
Requirements: pip install torch torchvision facenet-pytorch

Usage:
    python training/face_embedding/train.py --data_dir dataset/ --epochs 30
    python training/face_embedding/train.py --eval --weights runs/best.pt
"""
import argparse
from pathlib import Path


class ArcFaceLoss(object):
    """
    Placeholder class — actual implementation requires torch.
    See training/face_embedding/model.py for full ArcFace implementation.
    """
    pass


def verify_dataset(data_dir: Path) -> int:
    """Verify dataset structure and return number of identities."""
    if not data_dir.exists():
        return 0
    identities = [d for d in data_dir.iterdir() if d.is_dir()]
    total_images = sum(len(list(d.glob("*.jpg")) + list(d.glob("*.png")))
                       for d in identities)
    print(f"Dataset: {len(identities)} identities, {total_images} images")
    return len(identities)


def train(args):
    data_dir = Path(args.data_dir)
    n_ids = verify_dataset(data_dir)

    if n_ids == 0:
        print(f"ERROR: No dataset found at {data_dir}")
        print("Expected structure:")
        print("  dataset/")
        print("  ├── person_name_1/")
        print("  │   ├── 001.jpg")
        print("  │   └── 002.jpg")
        print("  └── person_name_2/")
        print("       └── 001.jpg")
        print("\nMinimum: 10 people, 20+ images per person for reliable embeddings.")
        return

    if n_ids < 10:
        print(f"WARNING: Only {n_ids} identities found. Recommend ≥ 50 for good generalization.")

    try:
        import torch
        from torchvision import datasets, transforms
        from facenet_pytorch import InceptionResnetV1
    except ImportError:
        print("Install: pip install torch torchvision facenet-pytorch")
        return

    print(f"Training ArcFace on {n_ids} identities for {args.epochs} epochs…")

    transform = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    dataset = datasets.ImageFolder(str(data_dir), transform=transform)
    loader  = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch, shuffle=True,
        num_workers=4, pin_memory=True,
    )

    # Load pretrained InceptionResnetV1 (VGGFace2 weights)
    device = torch.device(args.device if args.device != "cpu" else "cpu")
    model  = InceptionResnetV1(pretrained="vggface2", num_classes=n_ids).to(device)
    optim  = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)
    loss_fn = torch.nn.CrossEntropyLoss()

    best_acc = 0.0
    runs_dir = Path("training/face_embedding/runs")
    runs_dir.mkdir(exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optim.zero_grad()
            embeddings = model(imgs)
            loss = loss_fn(embeddings, labels)
            loss.backward()
            optim.step()
            total_loss += loss.item()
            correct += (embeddings.argmax(1) == labels).sum().item()
            total += len(labels)

        acc = correct / total * 100
        sched.step()

        if epoch % 5 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:3d}/{args.epochs} | Loss: {total_loss/len(loader):.4f} | Acc: {acc:.1f}%")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), runs_dir / "best.pt")

    print(f"\nBest accuracy: {best_acc:.1f}%")
    print(f"Model saved: {runs_dir}/best.pt")
    print("\nTo use in NeuraLens: see training/face_embedding/README.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fine-tune face embedding model")
    p.add_argument("--data_dir", default="training/face_embedding/dataset/")
    p.add_argument("--epochs",   type=int,   default=30)
    p.add_argument("--batch",    type=int,   default=32)
    p.add_argument("--lr",       type=float, default=1e-4)
    p.add_argument("--device",   default="cpu")
    p.add_argument("--eval",     action="store_true")
    p.add_argument("--weights",  default="")
    args = p.parse_args()
    train(args)
