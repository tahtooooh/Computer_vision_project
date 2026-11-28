"""2D U-Net, skip attention extension and intensity baseline."""
import numpy as np
import torch
from scipy import ndimage as ndi
from torch import nn
from torch.nn import functional as F

SEGMENTERS = ("unet", "attention_unet")


def block(source: int, target: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(source, target, 3, padding=1, bias=False), nn.GroupNorm(4, target), nn.ReLU(inplace=True),
        nn.Conv2d(target, target, 3, padding=1, bias=False), nn.GroupNorm(4, target), nn.ReLU(inplace=True),
    )


class AttentionGate(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        inner = channels // 2
        self.skip = nn.Conv2d(channels, inner, 1)
        self.gate = nn.Conv2d(channels, inner, 1)
        self.score = nn.Conv2d(inner, 1, 1)

    def forward(self, skip, gate):
        return skip * self.score(F.relu(self.skip(skip) + self.gate(gate))).sigmoid()


class UNet(nn.Module):
    def __init__(self, attention: bool = False):
        super().__init__()
        widths = (12, 24, 48, 96)
        self.encoder = nn.ModuleList(block(a, b) for a, b in zip((1, *widths), widths))
        self.up = nn.ModuleList(nn.ConvTranspose2d(a, b, 2, stride=2)
                                for a, b in zip(widths[:0:-1], widths[-2::-1]))
        self.decoder = nn.ModuleList(block(2 * n, n) for n in widths[-2::-1])
        self.gates = nn.ModuleList(AttentionGate(n) for n in widths[-2::-1]) if attention else None
        self.output = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x):
        shortcuts = []
        for index, encoder in enumerate(self.encoder):
            x = encoder(x)
            if index < len(self.encoder) - 1:
                shortcuts.append(x)
                x = F.max_pool2d(x, 2)
        for index, (up, decoder, skip) in enumerate(zip(self.up, self.decoder, reversed(shortcuts))):
            x = up(x)
            if self.gates is not None:
                skip = self.gates[index](skip, x)
            x = decoder(torch.cat((skip, x), dim=1))
        return self.output(x)


class BCEDiceLoss(nn.Module):
    def forward(self, logits, target):
        target = target.float()
        probability = logits.float().sigmoid().flatten(1)
        flat = target.flatten(1)
        dice = (2 * (probability * flat).sum(1) + 1) / (probability.sum(1) + flat.sum(1) + 1)
        return F.binary_cross_entropy_with_logits(logits.float(), target) + 1 - dice.mean()


CONNECTIVITY = ndi.generate_binary_structure(2, 2)


def keep_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 1 or not mask.any():
        return mask.astype(bool, copy=False)
    labels, _ = ndi.label(mask, structure=CONNECTIVITY)
    survivors = np.bincount(labels.ravel()) >= min_area
    survivors[0] = False
    return survivors[labels]


def classical(image: np.ndarray, brain: np.ndarray, z: float, min_area: int) -> np.ndarray:
    mask = (image >= z) & brain
    closed = ndi.binary_closing(mask, structure=ndi.generate_binary_structure(2, 1))
    return keep_components((mask | closed) & brain, min_area)
