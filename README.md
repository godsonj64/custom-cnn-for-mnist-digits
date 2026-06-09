# Custom CNN for MNIST Digits

This project trains a convolutional neural network (CNN) to recognize handwritten
digits (0-9) using the classic MNIST-style dataset arranged in image folders.

## What it does

- **Task**: Image classification with 10 classes (digits 0-9).
- **Recommended model**: MobileNetV3-Small using transfer learning.
- **Baseline model**: A small CNN trained from scratch.
- **Metrics**: accuracy and macro F1 score.
- **Export formats**: PyTorch (`.pt`) and ONNX (`.onnx`).
- **Epochs**: 5 by default.

## Dataset format

The dataset uses the standard `image_folder` layout (see `data/README.md`):

```
data/
  train/
    0/  1/  2/  ...  9/
  val/
    0/  1/  2/  ...  9/
```

Each class folder contains image files (PNG/JPG) of handwritten digits.

## Quick start

```bash
pip install -r requirements.txt

# Train (uses configs/default.yaml)
bash scripts/run_train.sh

# Evaluate a trained checkpoint
python -m src.evaluate --config configs/default.yaml --checkpoint outputs/model.pt

# Export to PyTorch + ONNX
python -m src.export --config configs/default.yaml --checkpoint outputs/model.pt
```

## Choosing the model

Set `model.name` in `configs/default.yaml` to either:

- `mobilenet_v3_small` — transfer-learning model (recommended).
- `small_cnn` — lightweight baseline trained from scratch.

## Training output

The training loop prints one parseable line per epoch:

```
epoch 1/5 loss=0.3812 val_acc=0.9421
```

## Docker

```bash
docker build -t mnist-cnn .
docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/outputs:/app/outputs mnist-cnn
```
