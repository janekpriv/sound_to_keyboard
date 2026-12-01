"""Usage: python train.py [--data data_exploration/data] [--epochs 500] [--out path.pth]"""

import argparse

import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader

from keysound.dataset import KeyStrokeDataset, load_dataset
from keysound.model import DEFAULT_WEIGHTS, build_model, get_device, save_model


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    with torch.no_grad():
        for inputs, labels in loader:
            correct += (model(inputs.to(device)).argmax(1).cpu() == labels).sum().item()
    return correct / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_exploration/data")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--out", default=DEFAULT_WEIGHTS)
    args = parser.parse_args()

    X, labels = load_dataset(args.data)
    le = LabelEncoder()
    y = le.fit_transform(labels)
    classes = [str(c) for c in le.classes_]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    train_loader = DataLoader(KeyStrokeDataset(X_train, y_train, augment=True), batch_size=16, shuffle=True)
    test_loader = DataLoader(KeyStrokeDataset(X_test, y_test), batch_size=16)

    device = get_device()
    model = build_model(len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=300)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()
        print(f"epoch {epoch}: loss {epoch_loss / len(train_loader):.3f}")

        if epoch % 20 == 0 or epoch == args.epochs - 1:
            acc = evaluate(model, test_loader, device)
            print(f"  test accuracy {acc:.1%}")
            if acc > best_acc:
                best_acc = acc
                save_model(model, classes, args.out)

    print(f"best test accuracy: {best_acc:.1%}, saved to {args.out}")


if __name__ == "__main__":
    main()
