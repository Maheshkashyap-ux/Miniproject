from pathlib import Path

import torch

from src.segmentation.unet import UNet


def test_segmentation_best_checkpoint_loads_and_produces_mask():
    checkpoint = Path("models/segmentation/best_model.pth")
    assert checkpoint.exists()

    model = UNet(in_channels=3, out_channels=1, base_channels=8)
    payload = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(payload["model_state"])
    model.eval()

    logits = model(torch.zeros(2, 3, 128, 128))
    assert logits.shape == (2, 1, 128, 128)
    assert bool(torch.isfinite(logits).all())
