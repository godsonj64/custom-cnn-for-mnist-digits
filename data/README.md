# Dataset folder

Place your MNIST-style images here using the `image_folder` layout. Each digit
class gets its own subfolder, and images go inside the matching folder.

```
data/
  train/
    0/ img001.png img002.png ...
    1/ ...
    ...
    9/ ...
  val/
    0/ ...
    ...
    9/ ...
```

## How to get MNIST in this format

You can convert the classic MNIST dataset to image folders with torchvision:

```python
import os
from torchvision.datasets import MNIST

for split, train in [("train", True), ("val", False)]:
    ds = MNIST(root="_raw", train=train, download=True)
    for idx, (img, label) in enumerate(ds):
        out_dir = os.path.join("data", split, str(label))
        os.makedirs(out_dir, exist_ok=True)
        img.save(os.path.join(out_dir, f"{idx:06d}.png"))
```

Supported image extensions: `.png`, `.jpg`, `.jpeg`, `.bmp`.
