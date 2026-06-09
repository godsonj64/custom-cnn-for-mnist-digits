import argparse
import os

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score

from src.dataset import build_dataloaders
from src.model import build_model
from src.utils import load_config, set_seed, resolve_device, ensure_dir


def evaluate_accuracy(model, loader, device):
    """Compute validation accuracy over the whole validation set."""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
    return accuracy_score(all_labels, all_preds)


def train(config_path):
    """Full training routine: load data, train for N epochs, save checkpoint."""
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    device = resolve_device(cfg["train"]["device"])

    train_loader, val_loader = build_dataloaders(cfg)
    model = build_model(cfg).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )

    total_epochs = cfg["train"]["epochs"]
    for epoch in range(1, total_epochs + 1):
        model.train()
        running_loss = 0.0
        num_batches = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            num_batches += 1

        avg_loss = running_loss / max(num_batches, 1)
        val_acc = evaluate_accuracy(model, val_loader, device)
        print(f"epoch {epoch}/{total_epochs} loss={avg_loss:.4f} val_acc={val_acc:.4f}")

    out_dir = ensure_dir(cfg["train"]["output_dir"])
    ckpt_path = os.path.join(out_dir, cfg["train"]["checkpoint_name"])
    torch.save({"model_state": model.state_dict(), "config": cfg}, ckpt_path)
    print(f"[train] Saved checkpoint to {ckpt_path}")


def main():
    parser = argparse.ArgumentParser(description="Train the MNIST digit CNN.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
