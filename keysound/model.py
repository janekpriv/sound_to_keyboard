import string

import torch

from .coatnet import CoAtNet

DEFAULT_WEIGHTS = "data_exploration/best_coatnet.pth"


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def build_model(num_classes=26):
    return CoAtNet(
        image_size=(64, 64),
        in_channels=1,
        num_blocks=[2, 2, 3, 5, 2],
        channels=[64, 96, 192, 384, 768],
        num_classes=num_classes,
        block_types=["C", "T", "T", "T"],
    )


def save_model(model, classes, path):
    torch.save({"state_dict": model.state_dict(), "classes": list(classes)}, path)


def load_model(path, device):
    """Returns (model, classes). Also reads the notebook's plain state_dict (classes a-z)."""
    ckpt = torch.load(path, map_location=device)
    if "state_dict" in ckpt:
        state_dict, classes = ckpt["state_dict"], ckpt["classes"]
    else:
        state_dict, classes = ckpt, list(string.ascii_lowercase)

    model = build_model(len(classes))
    model.load_state_dict(state_dict)
    return model.to(device).eval(), classes
