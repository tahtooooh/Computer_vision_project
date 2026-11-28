"""Binary classification, pixel metrics and one-to-one 2D region matching."""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (auc, average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score)

import config as cfg
from models.unet import CONNECTIVITY

SIZE_BINS = ("small", "medium", "large")
PIXEL_FIELDS = ("pixel_dice", "pixel_iou", "pixel_precision", "pixel_recall")
REGION_FIELDS = ("num_gt_regions", "detected_regions", "missed_regions", "fp_regions")


def ratio(num, den, empty=0.0):
    return float(num / den) if den else empty


def classification_metrics(truth, probability, threshold):
    truth = np.asarray(truth)
    probability = np.asarray(probability)
    tn, fp, fn, tp = (int(n) for n in confusion_matrix(
        truth, probability >= threshold, labels=[0, 1]).ravel())
    summary = {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp, "threshold": threshold,
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp), "f1": ratio(2 * tp, 2 * tp + fn + fp),
        "roc_auc": None, "pr_auc": None, "average_precision": None,
    }
    if np.unique(truth).size == 2:
        precision, recall, _ = precision_recall_curve(truth, probability)
        summary.update(roc_auc=float(roc_auc_score(truth, probability)),
                       pr_auc=float(auc(recall, precision)),
                       average_precision=float(average_precision_score(truth, probability)))
    return summary


def error_type(truth: bool, decision: bool) -> str:
    return ("T" if truth == decision else "F") + ("P" if decision else "N")


def pixel_metrics(true, pred) -> dict:
    true, pred = np.asarray(true, dtype=bool), np.asarray(pred, dtype=bool)
    tp = int(np.count_nonzero(true & pred))
    fp = int(np.count_nonzero(pred & ~true))
    fn = int(np.count_nonzero(true & ~pred))
    both_empty = int(tp + fp + fn == 0)
    return {"pixel_dice": ratio(2 * tp, 2 * tp + fp + fn, both_empty),
            "pixel_iou": ratio(tp, tp + fp + fn, both_empty),
            "pixel_precision": ratio(tp, tp + fp, both_empty),
            "pixel_recall": ratio(tp, tp + fn, both_empty),
            "tp_pixels": tp, "fp_pixels": fp, "fn_pixels": fn}


class Regions:
    def __init__(self, mask):
        self.mask = np.asarray(mask, dtype=bool)
        self.labels, self.count = ndi.label(self.mask, structure=CONNECTIVITY)
        self.sizes = np.bincount(self.labels.ravel(), minlength=self.count + 1)[1:]
        self.bins = np.where(self.sizes < cfg.SMALL_LIMIT, 0, np.where(self.sizes <= cfg.MEDIUM_LIMIT, 1, 2))

    def compare(self, pred):
        pred = np.asarray(pred, dtype=bool)
        labels, n_pred = ndi.label(pred, structure=CONNECTIVITY)
        pred_sizes = np.bincount(labels.ravel(), minlength=n_pred + 1)[1:]
        detected = np.zeros(self.count, dtype=bool)
        matched = np.zeros(n_pred, dtype=bool)
        overlap = self.mask & pred
        if overlap.any():
            g, p = self.labels[overlap] - 1, labels[overlap] - 1
            active_g, ig = np.unique(g, return_inverse=True)
            active_p, ip = np.unique(p, return_inverse=True)
            shared = np.zeros((len(active_g), len(active_p)), dtype=np.int32)
            np.add.at(shared, (ig, ip), 1)
            union = self.sizes[active_g, None] + pred_sizes[None, active_p] - shared
            iou = shared / union
            valid = iou >= cfg.REGION_IOU
            # Prioritize maximum match count, and then maximum summed IoU.
            weight = valid * (min(shared.shape) + 1 + iou)
            rows, cols = linear_sum_assignment(weight, maximize=True)
            keep = valid[rows, cols]
            detected[active_g[rows[keep]]] = True
            matched[active_p[cols[keep]]] = True
        summary = {"num_gt_regions": self.count, "detected_regions": int(detected.sum()),
                   "missed_regions": int((~detected).sum()), "fp_regions": int((~matched).sum())}
        summary["region_recall"] = ratio(summary["detected_regions"], self.count, np.nan)
        predicted_bins = np.where(pred_sizes < cfg.SMALL_LIMIT, 0,
                                  np.where(pred_sizes <= cfg.MEDIUM_LIMIT, 1, 2))
        for index, label in enumerate(SIZE_BINS):
            subset = self.bins == index
            summary[f"gt_{label}"] = int(subset.sum())
            summary[f"detected_{label}"] = int((subset & detected).sum())
            summary[f"missed_{label}"] = int((subset & ~detected).sum())
            summary[f"fp_{label}"] = int(((predicted_bins == index) & ~matched).sum())
        return summary


def bootstrap(values: np.ndarray, weights: np.ndarray, choices: np.ndarray) -> tuple[float, float, float]:
    point = float(np.average(values, weights=weights))
    estimates = (values[choices] * weights[choices]).sum(1) / weights[choices].sum(1)
    lo, hi = np.quantile(estimates, (0.025, 0.975))
    return point, float(lo), float(hi)


def summarize_pixels(frame: pd.DataFrame) -> list[dict]:
    result = []
    for cohort_name, cohort in (("all", frame), ("positive", frame[frame.true_class == 1])):
        if cohort.empty:
            continue
        grouped = cohort.groupby("patient_id")[list(PIXEL_FIELDS)].agg(["mean", "size"])
        choices = np.random.default_rng(cfg.SEED).integers(0, len(grouped), (cfg.BOOTSTRAPS, len(grouped)))
        for metric in PIXEL_FIELDS:
            values = grouped[metric]["mean"].to_numpy()
            for unit, weights in (("slice", grouped[metric]["size"].to_numpy()),
                                  ("patient", np.ones(len(grouped)))):
                mean, lo, hi = bootstrap(values, weights, choices)
                result.append({"cohort": cohort_name, "unit": unit, "metric": metric,
                               "mean": mean, "ci95_low": lo if len(grouped) > 1 else None,
                               "ci95_high": hi if len(grouped) > 1 else None,
                               "patients": len(grouped), "slices": len(cohort)})
    return result


def region_totals(rows: pd.DataFrame) -> dict:
    fields = list(REGION_FIELDS) + [f"{measure}_{size}" for measure in ("gt", "detected", "missed", "fp")
                                   for size in SIZE_BINS]
    result = {field: int(rows[field].sum()) for field in fields}
    result["region_recall"] = ratio(result["detected_regions"], result["num_gt_regions"], None)
    for size in SIZE_BINS:
        result[f"recall_{size}"] = ratio(result[f"detected_{size}"], result[f"gt_{size}"], None)
    return result
