import os

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder, FakeData


def build_transforms(image_size, grayscale_input):
    """Build the image preprocessing pipeline (resize, to-tensor, normalize)."""
    steps = [transforms.Resize((image_size, image_size))]
    if grayscale_input:
        # Convert grayscale digits to 3 channels so pretrained models accept them.
        steps.append(transforms.Grayscale(num_output_channels=3))
    steps.append(transforms.ToTensor())
    steps.append(
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    )
    return transforms.Compose(steps)


def _make_fake_loader(cfg, tfm, num_classes):
    """Fallback dataset used when no real images exist (keeps the pipeline runnable)."""
    ds = FakeData(
        size=128,
        image_size=(3, cfg["data"]["image_size"], cfg["data"]["image_size"]),
        num_classes=num_classes,
        transform=transforms.Compose(
            [transforms.Resize((cfg["data"]["image_size"], cfg["data"]["image_size"])),
             transforms.ToTensor(),
             transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]
        ),
    )
    return DataLoader(ds, batch_size=cfg["data"]["batch_size"], shuffle=True)


def _has_images(path):
    """Check whether a folder contains any class subfolders with images."""
    if not os.path.isdir(path):
        return False
    for entry in os.scandir(path):
        if entry.is_dir():
            for f in os.scandir(entry.path):
                if f.is_file():
                    return True
    return False


def build_dataloaders(cfg):
    """Create training and validation DataLoaders from the configured folders."""
    data_cfg = cfg["data"]
    num_classes = cfg["model"]["num_classes"]
    tfm = build_transforms(data_cfg["image_size"], data_cfg["grayscale_input"])

    train_path = os.path.join(data_cfg["root"], data_cfg["train_dir"])
    val_path = os.path.join(data_cfg["root"], data_cfg["val_dir"])

    if _has_images(train_path) and _has_images(val_path):
        train_ds = ImageFolder(train_path, transform=tfm)
        val_ds = ImageFolder(val_path, transform=tfm)
        train_loader = DataLoader(
            train_ds,
            batch_size=data_cfg["batch_size"],
            shuffle=True,
            num_workers=data_cfg["num_workers"],
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=data_cfg["batch_size"],
            shuffle=False,
            num_workers=data_cfg["num_workers"],
        )
        return train_loader, val_loader

    # No real data present: use a synthetic dataset so the code still runs.
    print("[dataset] No images found in data folders; using synthetic FakeData.")
    fake = _make_fake_loader(cfg, tfm, num_classes)
    return fake, fake
