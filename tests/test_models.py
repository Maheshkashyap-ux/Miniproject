import torch

from src.classification.wound_classifier import WoundClassifier
from src.segmentation.unet import UNet


def test_unet_forward_dimensions():
    model = UNet(in_channels=3, out_channels=1, base_channels=8)
    output = model(torch.zeros(2, 3, 128, 128))
    assert output.shape == (2, 1, 128, 128)


def test_resnet_forward_dimensions():
    model = WoundClassifier(num_classes=2, pretrained=False)
    output = model(torch.zeros(2, 3, 224, 224))
    assert output.shape == (2, 2)
