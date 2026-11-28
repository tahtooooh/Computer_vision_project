"""Positive-logit Grad-CAM and supervised localization diagnostics."""
import numpy as np
import torch
from scipy.stats import rankdata
from torch.nn import functional as F

import config as cfg


def gradcam(model, layer, image: torch.Tensor, architecture: str):
    # norm5 output is modified in-place in DenseNet. A hook returns a clone so
    # the graph retains the original activation while subsequent ops use the copy.
    activations = []

    def capture(_module, _inputs, output):
        activations.append(output)
        if architecture == "densenet121":
            return output.clone()
        return None

    handle = layer.register_forward_hook(capture)
    try:
        with torch.enable_grad():
            logits = model(image).reshape(-1)
            activation = activations[0]
            gradient, = torch.autograd.grad(logits.sum(), activation)
            weights = gradient.mean(dim=(-2, -1), keepdim=True)
            cam = (weights * activation).sum(dim=1, keepdim=True).relu()
            cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
            maximum = cam.amax(dim=(-2, -1), keepdim=True)
            cam = cam / torch.where(maximum > 0, maximum, 1)
        return logits.detach().sigmoid(), cam[:, 0].detach()
    finally:
        handle.remove()


def focality(heatmap: np.ndarray) -> float:
    flat = heatmap.ravel()
    total = float(flat.sum(dtype=np.float64))
    if total <= 0:
        return 0.0
    k = max(1, round(cfg.TOP_FRACTION * flat.size))
    return float(np.partition(flat, -k)[-k:].sum(dtype=np.float64) / total)


def localization(heatmap: np.ndarray, mask: np.ndarray, threshold: float) -> dict:
    total = float(heatmap.sum(dtype=np.float64))
    area = int(mask.sum())
    inside = float(heatmap[mask].sum(dtype=np.float64) / total) if total and area else 0.0
    binary = (heatmap >= threshold) & (heatmap > 0)
    union = np.count_nonzero(binary | mask)
    return {"gradcam_EI": inside, "gradcam_rel_EI": inside / (area / mask.size) if area else 0.0,
            "gradcam_iou": float(np.count_nonzero(binary & mask) / union) if union else 0.0,
            "gradcam_null": not bool(total), "gradcam_focality": focality(heatmap)}


def similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Spearman correlation; undefined for constant maps."""
    a, b = (rankdata(x.ravel()) for x in (first, second))
    a, b = a - a.mean(), b - b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator else float("nan")
