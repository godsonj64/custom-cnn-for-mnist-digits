import os
import random

import numpy as np
import torch
import yaml


def load_config(path):
    """Read a YAML config file into a Python dictionary."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    """Make runs reproducible by fixing all random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_str):
    """Decide whether to run on GPU or CPU based on the config and availability."""
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def ensure_dir(path):
    """Create a folder if it does not already exist."""
    os.makedirs(path, exist_ok=True)
    return path
