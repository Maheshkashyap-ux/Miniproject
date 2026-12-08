"""Checkpoint-aware construction helpers for segmentation models."""

from __future__ import annotations

import torch

from src.segmentation.unet import UNet


def build_segmentation_model(config: dict | None = None) -> torch.nn.Module:
    config = config or {}
    architecture = str(config.get("architecture", "baseline")).lower()

    if architecture in {"baseline", "baseline_unet", "unet"}:
        return UNet(in_channels=3, out_channels=1, base_channels=8)

    if architecture in {"pretrained_unet", "pretrained_resnet34_unet", "smp_resnet34_unet"}:
        try:
            import segmentation_models_pytorch as smp
        except ImportError as exc:
            raise RuntimeError(
                "A pretrained segmentation checkpoint requires segmentation-models-pytorch"
            ) from exc
        return smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=1,
            activation=None,
        )

    raise ValueError(f"Unsupported segmentation architecture: {architecture}")
