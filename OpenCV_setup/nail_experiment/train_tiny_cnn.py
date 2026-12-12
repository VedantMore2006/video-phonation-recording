"""Train a tiny augmented CNN on guide-box crops and export to ONNX for OpenCV DNN."""

import argparse
from pathlib import Path
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


IMG_SIZE = 128
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_ONNX_OUT = Path(__file__).resolve().parent / "models" / "tiny_nail_cnn.onnx"


class TinyNailCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class CropDataset(Dataset):
    def __init__(self, samples, augment=False):
        self.samples = samples
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        bgr = cv2.imread(str(path))
        img = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        if self.augment:
            if random.random() < 0.5:
                img = cv2.flip(img, 1)
            angle = random.uniform(-20, 20)
            scale = random.uniform(0.85, 1.05)
            mat = cv2.getRotationMatrix2D((IMG_SIZE / 2, IMG_SIZE / 2), angle, scale)
            img = cv2.warpAffine(img, mat, (IMG_SIZE, IMG_SIZE), borderMode=cv2.BORDER_REFLECT_101)
            alpha = random.uniform(0.8, 1.2)
            beta = random.uniform(-20, 20)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1))
        return tensor, torch.tensor([label], dtype=torch.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pos-dir", type=Path, default=DEFAULT_DATA_DIR / "labeled_train" / "positive")
    parser.add_argument("--neg-dir", type=Path, default=DEFAULT_DATA_DIR / "train" / "negative")
    parser.add_argument("--test-clips-dir", type=Path, default=DEFAULT_DATA_DIR / "test_clips")
    parser.add_argument("--onnx-out", type=Path, default=DEFAULT_ONNX_OUT)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    pos = sorted(p for p in args.pos_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    neg = sorted(p for p in args.neg_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if len(neg) > len(pos):
        step = len(neg) / len(pos)
        neg = [neg[int(i * step)] for i in range(len(pos))]

    samples = [(p, 1.0) for p in pos] + [(p, 0.0) for p in neg]
    random.Random(42).shuffle(samples)
    val_n = int(len(samples) * 0.2)
    val_ds = CropDataset(samples[:val_n], augment=False)
    train_ds = CropDataset(samples[val_n:], augment=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyNailCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    best_acc = 0.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = (torch.sigmoid(model(xb)) >= 0.5).float()
                correct += (preds == yb).sum().item()
                total += yb.numel()
        acc = correct / total * 100
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        print(f"Epoch {epoch:02d}/{args.epochs} | val_acc={acc:.2f}%")

    model.load_state_dict(best_state)
    model.cpu().eval()
    args.onnx_out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    torch.onnx.export(
        model,
        dummy,
        str(args.onnx_out),
        input_names=["input"],
        output_names=["logit"],
        opset_version=13,
        dynamo=False,
    )
    print(f"Exported ONNX model to {args.onnx_out} (best val_acc={best_acc:.2f}%)")

    net = cv2.dnn.readNetFromONNX(str(args.onnx_out))
    print("\nHeld-out test clips (OpenCV DNN ONNX):")
    for clip_dir in sorted(args.test_clips_dir.iterdir()):
        if not clip_dir.is_dir():
            continue
        images = sorted(p for p in clip_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not images:
            continue
        passed = 0
        for p in images:
            bgr = cv2.imread(str(p))
            resized = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            blob = cv2.dnn.blobFromImage(resized, 1.0 / 255.0, (IMG_SIZE, IMG_SIZE), swapRB=True)
            net.setInput(blob)
            logit = float(net.forward()[0, 0])
            prob = 1.0 / (1.0 + np.exp(-logit))
            if prob >= 0.5:
                passed += 1
        tag = "POS" if clip_dir.name.endswith("_positive") else "NEG"
        print(f"  [{tag}] {clip_dir.name} ({len(images)} frames): passed_green={passed / len(images) * 100:.1f}%")


if __name__ == "__main__":
    main()
