"""Calibrate all decision rules exclusively on Val A and write the frozen manifest."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config as cfg
from collaboration.inter_task import base_mask, tune_rules
from data.dataset import preprocessing_signature
from evaluation.inference import MODEL_TYPES, evaluation_protocol, load_models, packets
from evaluation.metrics import Regions, classification_metrics, pixel_metrics
from models.classifiers import CLASSIFIERS, classifier
from models.gradcam import gradcam, localization, similarity
from models.unet import SEGMENTERS, classical
from training import reproducibility


def choose_classifiers(samples):
    truth = [sample.mask.any() for sample in samples]
    if len(set(truth)) < 2:
        raise ValueError("Need both classes on Val A")
    settings = {}
    positives = [sample for sample in samples if sample.mask.any()]
    for name in CLASSIFIERS:
        probability = [sample.probs[name] for sample in samples]
        theta = max(cfg.THRESHOLDS, key=lambda t: (
            classification_metrics(truth, probability, t)["f1"], -abs(t - 0.5), t
        ))
        cam_binary = max(cfg.CAM_BIN_THRESHOLDS, key=lambda t: np.mean([
            localization(sample.cams[name], sample.mask, t)["gradcam_iou"] for sample in positives
        ]))
        settings[name] = {"theta": theta, "cam_binary": cam_binary}
    return settings


def choose_segmenters(samples):
    settings = {}
    rows = []
    for name in (*SEGMENTERS, "classical"):
        def quality(params):
            threshold, area = params
            positive_dice = []
            all_dice = []
            fp = 0
            for s in samples:
                mask = (classical(s.image, s.brain, threshold, area) if name == "classical"
                        else base_mask(s.segmentations[name], threshold, area))
                metrics = pixel_metrics(s.mask, mask)
                all_dice.append(metrics["pixel_dice"])
                fp += metrics["fp_pixels"]
                if s.mask.any():
                    positive_dice.append(metrics["pixel_dice"])
            mean_pos = float(np.mean(positive_dice))
            mean_all = float(np.mean(all_dice))
            rows.append({"model": name, "threshold": threshold, "min_pred_area": area,
                         "positive_dice": mean_pos, "all_dice": mean_all, "fp_pixels": fp})
            return mean_pos, mean_all, -fp

        thresholds = cfg.CLASSICAL_Z if name == "classical" else cfg.SEG_THRESHOLDS
        threshold, area = max(((t, n) for t in thresholds for n in cfg.POST_AREAS), key=quality)
        settings[name] = {"threshold": threshold, "min_pred_area": area}
    return settings, rows


def sanity(samples, settings, device, batch_size, memory_format=torch.channels_last):
    positives = [s for s in samples if s.mask.any()]
    idx = np.random.default_rng(cfg.SEED).choice(
        len(positives), size=min(len(positives), cfg.SANITY_POSITIVES), replace=False)
    subset = [positives[i] for i in sorted(idx)]
    rows = []
    for name in CLASSIFIERS:
        torch.manual_seed(cfg.SEED + 1)
        random, layer = classifier(name, pretrained=False)
        random.requires_grad_(False).to(device, memory_format=memory_format).eval()
        threshold = settings[name]["cam_binary"]
        for start in range(0, len(subset), batch_size):
            batch = subset[start:start + batch_size]
            x = torch.from_numpy(np.stack([s.image for s in batch]))[:, None].to(device, memory_format=memory_format).requires_grad_(True)
            _, maps = gradcam(random, layer, x, name)
            for sample, shuffled in zip(batch, maps.cpu().numpy()):
                trained = sample.cams[name]
                rows.append({**sample.meta, "model": name,
                             "spearman": similarity(trained, shuffled),
                             "trained_EI": localization(trained, sample.mask, threshold)["gradcam_EI"],
                             "randomized_EI": localization(shuffled, sample.mask, threshold)["gradcam_EI"],
                             "trained_null": not trained.any(), "randomized_null": not shuffled.any()})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=cfg.CACHE)
    parser.add_argument("--run", type=Path, default=cfg.RUN)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--channels-first", action="store_true", help="Use contiguous NCHW inference")
    args = parser.parse_args()
    frozen = args.run / "frozen.json"
    if frozen.exists():
        raise FileExistsError(f"Calibration already frozen at {frozen}")
    for model in MODEL_TYPES:
        settings = args.run / "models" / f"{model}.json"
        if not settings.is_file():
            raise ValueError(f"Training must finish before calibration: {model}")
        budget = json.loads(settings.read_text(encoding="utf-8"))["epochs"]
        history = pd.read_csv(settings.with_suffix(".csv"))
        if history.epoch.tolist() != list(range(1, budget + 1)):
            raise ValueError(f"Incomplete training history for {model}")
    reproducibility(cfg.SEED)
    signature = preprocessing_signature(args.cache / "A")
    device = torch.device(args.device)
    memory_format = torch.contiguous_format if args.channels_first else torch.channels_last
    models, hashes = load_models(args.run, device, signature, memory_format=memory_format)
    val = list(packets(args.cache, "A", "val", models, device, args.batch, memory_format=memory_format))
    for module, _ in models.values():
        module.cpu()
    del models
    print(f"Calibrating on {len(val)} Val A slices", flush=True)
    classifiers = choose_classifiers(val)
    segmenters, rows = choose_segmenters(val)
    unet, resnet = segmenters["unet"], classifiers["resnet18"]
    collaboration = tune_rules(val, [Regions(s.mask) for s in val], resnet["theta"],
                               unet["threshold"], unet["min_pred_area"], resnet["cam_binary"])
    settings = {"calibrated_on": "A/val", "preprocessing_A": signature,
                "evaluation_protocol": evaluation_protocol(), "checkpoints_sha256": hashes,
                "inference_layout": "NCHW" if args.channels_first else "channels_last",
                "calibration_device": str(device),
                "classifiers": classifiers, "segmenters": segmenters, "collaboration": collaboration}
    pd.DataFrame(rows).to_csv(args.run / "val_segmentation_grid.csv", index=False)
    pd.DataFrame(sanity(val, classifiers, device, args.batch, memory_format)).to_csv(args.run / "val_gradcam_sanity.csv", index=False)
    staging = frozen.with_suffix(".tmp")
    staging.write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(staging, frozen)
    print(f"Frozen: {frozen}", flush=True)


if __name__ == "__main__":
    main()
