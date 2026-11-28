"""Validation-calibrated quality triage and additive re-examination."""
import numpy as np
import pandas as pd

import config as cfg
from evaluation.metrics import Regions, error_type, pixel_metrics, ratio
from models.gradcam import focality, localization
from models.unet import keep_components

TRIAGE_WEIGHTS = (0.25, 0.50, 0.75)
STRATEGIES = ("cls_only", "cam_only", "cls_or_cam", "late_fusion")


def base_mask(prob, high, area):
    return keep_components(prob >= high, area)


def combined_mask(strategy, base, prob, cls_prob, cam_focality, theta, settings, candidate):
    if base.any() or not settings["enabled"]:
        return base
    cls_hit = cls_prob >= theta
    cam_hit = cam_focality >= settings["focal"]
    if strategy == "cls_only":
        trigger = cls_hit
    elif strategy == "cam_only":
        trigger = cam_hit
    elif strategy == "cls_or_cam":
        trigger = cls_hit or cam_hit
    elif strategy == "late_fusion":
        trigger = ((cls_prob - theta) + (cam_focality - settings["focal"])) / 2 >= 0
    else:
        raise ValueError(f"Unknown collaboration strategy: {strategy}")
    return candidate(prob, settings["low"]) if trigger else base


def candidate_function(brain, area):
    def candidate(prob, low):
        return keep_components((prob >= low) & brain, area)
    return candidate


def ranking(frame, weight, high, budget=cfg.REVIEW_BUDGET, theta=0.5):
    disagreement = frame.cls_pred != frame.unet_pred_non_empty
    seg_support = np.clip((frame.unet_max_prob - high) / max(high, 1 - high) + 0.5, 0, 1)
    score = weight * abs(frame.cls_prob - theta) / max(theta, 1 - theta) + (1 - weight) * abs(seg_support - 0.5) * 2
    ordered = frame[disagreement].assign(triage_score=score[disagreement]).sort_values(
        ["triage_score", "patient_id", "slice_id"], ascending=[False, True, True]
    )
    limit = int(np.floor(len(frame) * budget))
    reviewed = frame.index.isin(ordered.index[:limit])
    errors = (frame.cls_pred != frame.true_class) | (frame.unet_pred_non_empty != frame.true_class)
    return reviewed, disagreement, {"budget_fraction": budget, "review_limit": limit,
                                    "reviewed": int(reviewed.sum()), "disagreements": int(disagreement.sum()),
                                    "total_presence_errors": int(errors.sum()),
                                    "errors_caught": int((reviewed & errors).sum()),
                                    "missed_regions_in_review": int(frame.loc[reviewed, "missed_regions"].sum()),
                                    "fp_regions_in_review": int(frame.loc[reviewed, "fp_regions"].sum()),
                                    "error_capture": ratio((reviewed & errors).sum(), errors.sum(), None),
                                    "review_precision": ratio((reviewed & errors).sum(), reviewed.sum(), None)}


def master_row(meta, truth, cls_prob, probability, cam, mask, settings, target=None):
    target = target if target is not None else Regions(truth)
    true_label, decision = bool(truth.any()), bool(cls_prob >= settings["theta"])
    pixels = probability.ravel()
    k = max(1, round(cfg.TOP_FRACTION * probability.size))
    return {**meta, "true_class": int(true_label), "lesion_pixel_area": int(truth.sum()),
            "cls_prob": float(cls_prob), "cls_pred": int(decision), "cls_error_type": error_type(true_label, decision),
            "unet_max_prob": float(pixels.max()), "unet_mean_top_prob": float(np.partition(pixels, -k)[-k:].mean()),
            "unet_pred_non_empty": int(mask.any()), **localization(cam, truth, settings["cam_binary"]),
            **pixel_metrics(truth, mask), **target.compare(mask)}


def tune_rules(packets, truth_regions, theta, high, area, cam_threshold):
    master_rows, alternatives = [], {strategy: [] for strategy in STRATEGIES}
    # Raw total is fixed across candidate rules, so delta Dice can be accumulated directly.
    baseline = []
    cache = {}
    lows = [x for x in (0.025, *cfg.SEG_THRESHOLDS) if x < high]
    for index, (packet, target) in enumerate(zip(packets, truth_regions)):
        probability = packet.segmentations["unet"]
        base = base_mask(probability, high, area)
        base_score = pixel_metrics(packet.mask, base)["pixel_dice"]
        if packet.mask.any():
            baseline.append(base_score)
        master_rows.append(master_row(packet.meta, packet.mask, packet.probs["resnet18"], probability,
                                      packet.cams["resnet18"], base, {"theta": theta, "cam_binary": cam_threshold}, target))
        if not base.any():
            candidate = candidate_function(packet.brain, area)
            for low in lows:
                pred = candidate(probability, low)
                regions = target.compare(pred)
                cache[index, low] = (pixel_metrics(packet.mask, pred)["pixel_dice"] - base_score,
                                     regions["detected_small"], regions["fp_regions"], bool(pred.any()))
    frame = pd.DataFrame(master_rows)
    def triage_quality(weight):
        _, _, summary = ranking(frame, weight, high, theta=theta)
        return (summary["errors_caught"], summary["missed_regions_in_review"],
                summary["fp_regions_in_review"], -abs(weight - 0.5))

    triage_weight = max(TRIAGE_WEIGHTS, key=triage_quality)
    focalities = frame.gradcam_focality.to_numpy()
    for strategy in STRATEGIES:
        focals = (cfg.CAM_FOCAL_THRESHOLDS[0],) if strategy == "cls_only" else cfg.CAM_FOCAL_THRESHOLDS
        for low in lows:
            for focal in focals:
                delta, recovered, false_positives, added = 0., 0, 0, 0
                for index, packet in enumerate(packets):
                    if (index, low) not in cache:
                        continue
                    cls_value = packet.probs["resnet18"]
                    cam_value = focalities[index]
                    cls_hit, cam_hit = cls_value >= theta, cam_value >= focal
                    triggers = (cls_hit, cam_hit, cls_hit or cam_hit,
                                ((cls_value - theta) + (cam_value - focal)) / 2 >= 0)
                    if not triggers[STRATEGIES.index(strategy)]:
                        continue
                    change, small, fp, positive = cache[index, low]
                    delta += change if packet.mask.any() else 0
                    recovered += small
                    false_positives += fp
                    added += int(positive)
                # Conservative Val A objective using positive Dice, small-region yield and FP/slice.
                utility = delta / max(1, len(baseline)) + 0.01 * (recovered - false_positives) / len(packets)
                alternatives[strategy].append(((utility, recovered, -false_positives, -added),
                                               {"enabled": True, "low": low, "focal": focal}))
    return {"triage_weight": triage_weight, "review_budget": cfg.REVIEW_BUDGET,
            "strategies": {name: max(options, key=lambda option: option[0])[1]
                           for name, options in alternatives.items()}}
