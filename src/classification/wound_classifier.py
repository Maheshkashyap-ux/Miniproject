"""ResNet backbone for verified wound-versus-healthy classification."""

import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights


class WoundClassifier(nn.Module):
    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.backbone(inputs)
