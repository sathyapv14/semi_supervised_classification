"""Model definition and checkpoint loading.

The checkpoints come from the training notebook (semi_supervised_resnet18.ipynb):
a torchvision ResNet-18 whose last layer (fc) was replaced with a 10-class layer.
"""
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

# Same order the notebook used: sorted(df["label"].unique())
CLASSES = ["cane", "cavallo", "elefante", "farfalla", "gallina",
           "gatto", "mucca", "pecora", "ragno", "scoiattolo"]

ENGLISH = {
    "cane": "dog", "cavallo": "horse", "elefante": "elephant",
    "farfalla": "butterfly", "gallina": "chicken", "gatto": "cat",
    "mucca": "cow", "pecora": "sheep", "ragno": "spider", "scoiattolo": "squirrel",
}

NUM_CLASSES = len(CLASSES)

# Checkpoint files the notebook saved, with a friendly name for each.
CHECKPOINTS = {
    "Phase 2 student": "phase2_r1.pt",
    "Rotation-robust teacher": "teacher_rot.pt",
    "Phase 1 model": "phase1_best.pt",
}


def build_model() -> nn.Module:
    """ResNet-18 with a 10-class head. No pretrained download needed:
    the trained weights are loaded from our own checkpoint."""
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    return m


def load_model(path: str | Path, device: str = "cpu") -> nn.Module:
    """Build the model and load a saved state_dict into it."""
    model = build_model()
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def find_checkpoints(models_dir: str | Path) -> dict[str, Path]:
    """Return {friendly name: path} for the checkpoints present in models_dir."""
    models_dir = Path(models_dir)
    return {name: models_dir / f for name, f in CHECKPOINTS.items()
            if (models_dir / f).exists()}
