"""Shared forward passes and integrity checks for validation and frozen evaluation."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import config as cfg
from data.dataset import Slices, preprocessing_signature
from models.classifiers import CLASSIFIERS, classifier
from models.gradcam import gradcam
from models.unet import SEGMENTERS, UNet

MODEL_TYPES = (*CLASSIFIERS, *SEGMENTERS)


@dataclass
class Packet:
    image: np.ndarray
    mask: np.ndarray
    brain: np.ndarray
    mask2: np.ndarray | None
    meta: dict
    probs: dict
    cams: dict
    segmentations: dict


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def protocol(signature):
    return {key: signature[key] for key in (
        "version", "seed", "image_size", "brain_p99_fraction", "min_brain_slice_fraction"
    )}


def evaluation_protocol():
    return {"region_iou": cfg.REGION_IOU, "size_bins": [cfg.SMALL_LIMIT, cfg.MEDIUM_LIMIT],
            "gt_min_area": cfg.MIN_GT_REGION, "top_fraction": cfg.TOP_FRACTION}


def load_models(run, device, signature, expected=None, *, memory_format=torch.channels_last):
    models, hashes = {}, {}
    for name in MODEL_TYPES:
        path = run / "models" / f"{name}.pt"
        hashes[name] = digest(path)
        if expected is not None and hashes[name] != expected[name]:
            raise ValueError(f"Checkpoint changed after calibration: {name}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint["architecture"], checkpoint["train_split"], checkpoint["selected_on"],
                checkpoint["preprocessing_A"]) != (name, "A/train", "A/val", signature):
            raise ValueError(f"Unexpected checkpoint origin: {path}")
        model, layer = classifier(name) if name in CLASSIFIERS else (UNet(name == "attention_unet"), None)
        model.load_state_dict(checkpoint["state"])
        model.requires_grad_(False).to(device, memory_format=memory_format).eval()
        models[name] = (model, layer)
    return models, hashes


def packets(cache, dataset, split, models, device, batch_size, *, memory_format=torch.channels_last):
    slices = Slices(cache, dataset, split, return_aux=True)
    loader = DataLoader(slices, batch_size=batch_size, pin_memory=device.type == "cuda")
    for index, (image, mask, _, meta) in enumerate(loader, start=1):
        inputs = image.to(device, non_blocking=True, memory_format=memory_format)
        outputs, cams, shapes = {}, {}, {}
        for name in CLASSIFIERS:
            model, layer = models[name]
            probability, heatmap = gradcam(model, layer, inputs.detach().requires_grad_(True), name)
            outputs[name], cams[name] = probability.cpu().numpy(), heatmap.cpu().numpy()
        with torch.inference_mode():
            for name in SEGMENTERS:
                model, _ = models[name]
                shapes[name] = model(inputs).sigmoid()[:, 0].cpu().numpy()
        for row in range(len(image)):
            yield Packet(
                image[row, 0].numpy(), mask[row, 0].numpy().astype(bool), meta["brain"][row].numpy(),
                meta["mask2"][row].numpy() if "mask2" in meta else None,
                {key: meta[key][row] for key in ("dataset", "split", "patient_id", "exam_id", "slice_id")},
                {key: values[row] for key, values in outputs.items()},
                {key: values[row] for key, values in cams.items()},
                {key: values[row] for key, values in shapes.items()},
            )
        if index % 100 == 0:
            print(f"{dataset}/{split}: {min(index * batch_size, len(slices))}/{len(slices)} slices", flush=True)
