import torch
import pytest

from src.segmentation.model_factory import build_segmentation_model


def test_baseline_factory_output_shape():
    model = build_segmentation_model({"architecture": "baseline_unet"})
    output = model(torch.zeros(2, 3, 128, 128))
    assert output.shape == (2, 1, 128, 128)


def test_pretrained_aliases_match_same_factory_contract():
    for architecture in ("pretrained_unet", "pretrained_resnet34_unet", "smp_resnet34_unet"):
        try:
            build_segmentation_model({"architecture": architecture})
        except RuntimeError as exc:
            assert "segmentation-models-pytorch" in str(exc)


def test_unknown_architecture_is_rejected():
    with pytest.raises(ValueError, match="Unsupported segmentation architecture"):
        build_segmentation_model({"architecture": "invented-network"})
