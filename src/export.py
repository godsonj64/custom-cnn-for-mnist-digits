import argparse
import os

import torch

from src.model import build_model
from src.utils import load_config, resolve_device, ensure_dir


def export(config_path, checkpoint_path):
    """Export the trained model to both PyTorch (.pt) and ONNX (.onnx) files."""
    cfg = load_config(config_path)
    device = resolve_device(cfg["train"]["device"])

    model = build_model(cfg).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    out_dir = ensure_dir(cfg["export"]["output_dir"])

    # PyTorch export
    pt_path = os.path.join(out_dir, cfg["export"]["pytorch_name"])
    torch.save({"model_state": model.state_dict(), "config": cfg}, pt_path)
    print(f"[export] Saved PyTorch model to {pt_path}")

    # ONNX export
    image_size = cfg["data"]["image_size"]
    dummy = torch.randn(1, 3, image_size, image_size, device=device)
    onnx_path = os.path.join(out_dir, cfg["export"]["onnx_name"])
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["logits"],
        opset_version=cfg["export"]["opset"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    print(f"[export] Saved ONNX model to {onnx_path}")


def main():
    parser = argparse.ArgumentParser(description="Export the trained digit CNN.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default="outputs/model.pt")
    args = parser.parse_args()
    export(args.config, args.checkpoint)


if __name__ == "__main__":
    main()
