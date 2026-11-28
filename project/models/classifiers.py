"""ImageNet classifiers adapted to a single FLAIR input channel."""
import torch
from torch import nn
from torchvision.models import DenseNet121_Weights, ResNet18_Weights, densenet121, resnet18

CLASSIFIERS = ("resnet18", "densenet121")


def classifier(name: str, pretrained: bool = False) -> tuple[nn.Module, nn.Module]:
    if name == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        first = model.conv1
        target = model.layer4[-1].conv2
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif name == "densenet121":
        model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        first = model.features.conv0
        target = model.features.norm5
        model.classifier = nn.Linear(model.classifier.in_features, 1)
    else:
        raise ValueError(f"Unknown classifier: {name}")
    mono = nn.Conv2d(1, first.out_channels, first.kernel_size, first.stride,
                     first.padding, bias=False)
    if pretrained:
        with torch.no_grad():
            mono.weight.copy_(first.weight.mean(dim=1, keepdim=True))
    if name == "resnet18":
        model.conv1 = mono
    else:
        model.features.conv0 = mono
    return model, target
