"""Fine-tune ResNet-50 on NEU surface defects."""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def loaders(root: str, batch: int):
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_ds = datasets.ImageFolder(Path(root) / "train/images", train_tf)
    val_ds = datasets.ImageFolder(Path(root) / "validation/images", val_tf)
    return (
        DataLoader(train_ds, batch, shuffle=True, num_workers=2),
        DataLoader(val_ds, batch, num_workers=2),
        train_ds.classes,
    )


def main(args):
    train_dl, val_dl, classes = loaders(args.data, args.batch)
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model = model.to(DEVICE)

    opt = torch.optim.AdamW([
        {"params": model.fc.parameters(), "lr": 1e-3},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("fc")], "lr": 1e-5},
    ])
    loss_fn = nn.CrossEntropyLoss()

    best = 0.0
    for epoch in range(args.epochs):
        model.train()
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()

        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for x, y in val_dl:
                preds += model(x.to(DEVICE)).argmax(1).cpu().tolist()
                targets += y.tolist()
        acc = sum(p == t for p, t in zip(preds, targets)) / len(targets)
        print(f"epoch {epoch+1}/{args.epochs}  val_acc={acc:.4f}")
        if acc > best:
            best = acc
            torch.save({"state_dict": model.state_dict(), "classes": classes}, "best_model.pt")

    print(f"\nBest val accuracy: {best:.4f}\n")
    print(classification_report(targets, preds, target_names=classes))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/NEU-DET")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=32)
    main(p.parse_args())
