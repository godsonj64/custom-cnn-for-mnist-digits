import torch

from src.model import SmallCNN, build_model


def _base_cfg(name):
    return {
        "model": {"name": name, "num_classes": 10, "pretrained": False},
    }


def test_small_cnn_forward_shape():
    model = SmallCNN(num_classes=10)
    model.eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 10)


def test_build_small_cnn_via_config():
    model = build_model(_base_cfg("small_cnn"))
    model.eval()
    x = torch.randn(4, 3, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (4, 10)


def test_build_mobilenet_forward_shape():
    model = build_model(_base_cfg("mobilenet_v3_small"))
    model.eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 10)
