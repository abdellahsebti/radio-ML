"""Model architectures for Chest X-Ray classification."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models


class ChestXRayModel(nn.Module):
    def __init__(
        self,
        num_classes: int,
        backbone: str = "densenet121",
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone.lower()
        self.num_classes = num_classes

        if self.backbone_name == "densenet121":
            weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
            net = models.densenet121(weights=weights)
            in_features = net.classifier.in_features
            net.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
            self.net = net
            self.gradcam_layer = self.net.features.denseblock4.denselayer16.conv2

        elif self.backbone_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            net = models.resnet50(weights=weights)
            in_features = net.fc.in_features
            net.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
            self.net = net
            self.gradcam_layer = self.net.layer4[-1].conv3

        elif self.backbone_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            net = models.efficientnet_b0(weights=weights)
            in_features = net.classifier[1].in_features
            net.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
            self.net = net
            self.gradcam_layer = self.net.features[-1][0]

        else:
            raise ValueError(
                f"Unsupported backbone '{backbone}'. Choose from: densenet121, resnet50, efficientnet_b0."
            )

    def forward(self, x):
        return self.net(x)
