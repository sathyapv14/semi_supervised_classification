"""Prediction: the same preprocessing and test-time tricks as the notebook.

- Greyscale input (the labelled training images were greyscale)
- Resize to 256x256 (the final Phase 2 setting)
- Average softmax over 4 rotations x horizontal flip = 8 views
- Optionally average several models (ensemble)
"""
import torch
from PIL import Image
from torchvision import transforms

from src.model import CLASSES, ENGLISH

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def make_transform(size: int = 256):
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


@torch.no_grad()
def predict_probs(models, image: Image.Image, size: int = 256, tta: bool = True) -> torch.Tensor:
    """Return class probabilities (shape [10]) for one PIL image."""
    if not isinstance(models, (list, tuple)):
        models = [models]
    x = make_transform(size)(image.convert("RGB")).unsqueeze(0)   # [1, 3, H, W]

    if tta:
        views = [torch.rot90(x, k, dims=(2, 3)) for k in range(4)]
        views += [torch.flip(v, dims=[3]) for v in views]
    else:
        views = [x]
    batch = torch.cat(views)                                       # [8, 3, H, W]

    total = torch.zeros(len(CLASSES))
    for m in models:
        total += m(batch).softmax(1).mean(0)
    return total / len(models)


def top_k(probs: torch.Tensor, k: int = 3):
    """[(italian, english, probability), ...] sorted from most to least likely."""
    p, idx = probs.topk(k)
    return [(CLASSES[i], ENGLISH[CLASSES[i]], float(v)) for v, i in zip(p, idx)]
