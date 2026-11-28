"""Evaluate fixed checkpoints and Val A decisions on Test A or ISBI B."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
import torch

import config as cfg
from collaboration.inter_task import STRATEGIES, base_mask, candidate_function, combined_mask, master_row, ranking
from data.dataset import preprocessing_signature
from evaluation.figures import case_plot, classification_plots, cross_plot
from evaluation.inference import evaluation_protocol, load_models, packets, protocol
from evaluation.metrics import Regions, classification_metrics, error_type, pixel_metrics, region_totals, summarize_pixels
from models.classifiers import CLASSIFIERS
from models.gradcam import focality, localization
from models.unet import SEGMENTERS, classical
from training import reproducibility

SEG_METHODS = (*SEGMENTERS, "classical", *STRATEGIES)


def masks_for(sample, settings):
    predictions = {}
    for name, rule in settings["segmenters"].items():
        threshold, minimum = rule["threshold"], rule["min_pred_area"]
        predictions[name] = (classical(sample.image, sample.brain, threshold, minimum) if name == "classical"
                             else base_mask(sample.segmentations[name], threshold, minimum))
    candidate = candidate_function(sample.brain, settings["segmenters"]["unet"]["min_pred_area"])
    for strategy in STRATEGIES:
        predictions[strategy] = combined_mask(
            strategy, predictions["unet"], sample.segmentations["unet"], sample.probs["resnet18"],
            focality(sample.cams["resnet18"]), settings["classifiers"]["resnet18"]["theta"],
            settings["collaboration"]["strategies"][strategy], candidate
        )
        if np.any(predictions["unet"] & ~predictions[strategy]):
            raise RuntimeError("The collaboration rule removed a baseline U-Net pixel")
    return predictions


class Results:
    def __init__(self, folder, settings, reference):
        self.folder, self.settings, self.reference = folder, settings, reference
        self.master = []
        self.classes = {name: [] for name in CLASSIFIERS}
        self.segments = {name: [] for name in SEG_METHODS}
        self.examples = {}
        self.metric_keys = None
        self.error_fp, self.error_fn = [], []

    def collect(self, sample, predictions):
        truth = sample.mask
        ground_truth = Regions(truth)
        meta = {**sample.meta, "reference": self.reference}
        positive = bool(truth.any())
        classifier_rule = self.settings["classifiers"]["resnet18"]
        base = predictions["unet"]
        row = master_row(meta, truth, sample.probs["resnet18"], sample.segmentations["unet"],
                         sample.cams["resnet18"], base, classifier_rule, ground_truth)
        self.master.append(row)
        for name in CLASSIFIERS:
            rules = self.settings["classifiers"][name]
            prob = sample.probs[name]
            decision = bool(prob >= rules["theta"])
            self.classes[name].append({**meta, "true_label": int(positive), "pred_prob": float(prob),
                                       "pred_decision": int(decision), "error_type": error_type(positive, decision),
                                       **localization(sample.cams[name], truth, rules["cam_binary"])})
        for method, pred in predictions.items():
            values = ({key: value for key, value in row.items() if key in self.metric_keys}
                      if method == "unet" and self.metric_keys is not None
                      else {**pixel_metrics(truth, pred), **ground_truth.compare(pred)})
            if method == "unet" and self.metric_keys is None:
                self.metric_keys = tuple(values)
            self.segments[method].append({**meta, "model": method, "true_class": int(positive),
                                          "changed_from_unet": bool((pred != base).any()), **values})
        self.error_fp.append(np.packbits(base & ~truth))
        self.error_fn.append(np.packbits(truth & ~base))
        kind = {"FN": "faux_negatif", "FP": "faux_positif"}.get(row["cls_error_type"], "correct")
        high = self.settings["segmenters"]["unet"]["threshold"]
        rule = self.settings["collaboration"]["strategies"]["cls_or_cam"]
        changed = self.segments["cls_or_cam"][-1]
        if changed["detected_regions"] > row["detected_regions"]:
            self.examples.setdefault("region_recuperee", (sample, row, base, predictions["cls_or_cam"]))
        if rule["enabled"] and not base.any() and float(sample.segmentations["unet"].max()) >= high:
            self.examples.setdefault("seuil_et_filtrage", (sample, row, base, predictions["cls_or_cam"]))
        self.examples.setdefault(kind, (sample, row, base, predictions["cls_or_cam"]))

    def export(self):
        folder = self.folder
        folder.mkdir(parents=True)
        plots = folder / "figures"
        plots.mkdir()
        master = pd.DataFrame(self.master)
        unet = self.settings["segmenters"]["unet"]
        collaboration = self.settings["collaboration"]
        reviewed, disagreement, triage = ranking(master, collaboration["triage_weight"], unet["threshold"],
                                                  collaboration["review_budget"],
                                                  self.settings["classifiers"]["resnet18"]["theta"])
        master["triage_disagreement"], master["triage_reviewed"] = disagreement, reviewed
        master.to_csv(folder / "master_slices.csv", index=False)
        np.savez_compressed(folder / "unet_pixel_errors.npz", fp=np.stack(self.error_fp),
                            fn=np.stack(self.error_fn), shape=np.array([cfg.SIZE, cfg.SIZE]))
        class_frames = {name: pd.DataFrame(rows) for name, rows in self.classes.items()}
        class_summary, cam_summary = {}, {}
        for name, frame in class_frames.items():
            frame.to_csv(folder / f"classification_{name}.csv", index=False)
            class_summary[name] = classification_metrics(frame.true_label, frame.pred_prob,
                                                          self.settings["classifiers"][name]["theta"])
            pos, neg = frame[frame.true_label == 1], frame[frame.true_label == 0]
            cam_summary[name] = {"positive_slices": len(pos), "negative_slices": len(neg),
                                 "positive_null": int(pos.gradcam_null.sum()),
                                 "negative_null": int(neg.gradcam_null.sum()),
                                 "positive_mean_EI": float(pos.gradcam_EI.mean()) if len(pos) else None,
                                 "positive_mean_relative_EI": float(pos.gradcam_rel_EI.mean()) if len(pos) else None,
                                 "positive_mean_IoU": float(pos.gradcam_iou.mean()) if len(pos) else None,
                                 "negative_pos_decision_mean_focality": self._mean_focality(neg[neg.pred_decision == 1]),
                                 "negative_neg_decision_mean_focality": self._mean_focality(neg[neg.pred_decision == 0])}
        classification_plots(class_frames, class_summary, plots)
        metric_rows, region_rows, patient_rows, segment_frames, ablation = [], [], [], [], []
        for name, rows in self.segments.items():
            frame = pd.DataFrame(rows)
            segment_frames.append(frame)
            stats = summarize_pixels(frame)
            metric_rows.extend({"model": name, **record} for record in stats)
            totals = region_totals(frame)
            region_rows.append({"model": name, **totals})
            for patient, group in frame.groupby("patient_id"):
                patient_rows.append({"model": name, "patient_id": patient, "slices": len(group),
                                     **region_totals(group)})
            positive = frame[frame.true_class == 1]
            ablation.append({"model": name, "positive_mean_dice": positive.pixel_dice.mean(),
                             "changed_slices_vs_unet": int(frame.changed_from_unet.sum()),
                             "detected_small": totals["detected_small"], "missed_regions": totals["missed_regions"],
                             "fp_regions": totals["fp_regions"], "region_recall": totals["region_recall"]})
        pd.concat(segment_frames, ignore_index=True).to_csv(folder / "segmentation_slices.csv", index=False)
        for name, records in (("pixel_summary", metric_rows), ("region_summary", region_rows),
                              ("region_by_patient", patient_rows), ("ablation", ablation)):
            pd.DataFrame(records).to_csv(folder / f"{name}.csv", index=False)
        cross = master.groupby("cls_error_type").agg(
            slices=("slice_id", "size"), missed_regions=("missed_regions", "sum"), fp_regions=("fp_regions", "sum"),
            positive_slices=("true_class", "sum"), baseline_non_empty=("unet_pred_non_empty", "sum")
        ).reset_index()
        cross["missed_regions_per_slice"] = cross.missed_regions / cross.slices
        cross["fp_regions_per_slice"] = cross.fp_regions / cross.slices
        cross.to_csv(folder / "cross_errors.csv", index=False)
        cross_plot(cross, plots)
        example_rows = []
        for key, (sample, row, base, repaired) in self.examples.items():
            title = f'{row["dataset"]} · {row["patient_id"]} · coupe {row["slice_id"]} · {row["cls_error_type"]}'
            case_plot(sample.image, sample.mask, sample.cams["resnet18"], base, repaired, title, plots / key)
            example_rows.append({"figure": key, "patient_id": row["patient_id"], "slice_id": row["slice_id"],
                                 "classification": row["cls_error_type"], "cls_prob": row["cls_prob"],
                                 "gradcam_EI": row["gradcam_EI"], "pixel_dice": row["pixel_dice"]})
        pd.DataFrame(example_rows).to_csv(folder / "examples.csv", index=False)
        summary = {"slices": len(master), "patients": int(master.patient_id.nunique()),
                   "positive": int(master.true_class.sum()), "classification": class_summary,
                   "gradcam": cam_summary, "triage": triage}
        (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @staticmethod
    def _mean_focality(frame):
        return float(frame.gradcam_focality.mean()) if len(frame) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=cfg.CACHE)
    parser.add_argument("--run", type=Path, default=cfg.RUN)
    parser.add_argument("--dataset", choices=["A", "B"], required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    reproducibility(cfg.SEED)
    settings = json.loads((args.run / "frozen.json").read_text(encoding="utf-8"))
    signature = preprocessing_signature(args.cache / "A")
    test_signature = preprocessing_signature(args.cache / args.dataset)
    if (settings["calibrated_on"] != "A/val" or settings["preprocessing_A"] != signature
            or protocol(signature) != protocol(test_signature)
            or settings["evaluation_protocol"] != evaluation_protocol()):
        raise ValueError("Frozen experiment and preprocessing protocol do not match")
    out = args.run / ("test_A" if args.dataset == "A" else "external_B")
    if out.exists():
        raise FileExistsError(f"Evaluation already exists: {out}")
    device = torch.device(args.device)
    layouts = {"NCHW": torch.contiguous_format, "channels_last": torch.channels_last}
    memory_format = layouts[settings.get("inference_layout", "channels_last")]
    models, _ = load_models(args.run, device, signature, settings["checkpoints_sha256"],
                            memory_format=memory_format)
    stage = Path(tempfile.mkdtemp(prefix=f".{out.name}-", dir=args.run))
    try:
        primary = Results(stage / "mask1", settings, "consensus" if args.dataset == "A" else "ISBI_mask1")
        secondary = Results(stage / "mask2", settings, "ISBI_mask2") if args.dataset == "B" else None
        split = "test" if args.dataset == "A" else "external"
        for sample in packets(args.cache, args.dataset, split, models, device, args.batch,
                              memory_format=memory_format):
            predictions = masks_for(sample, settings)
            primary.collect(sample, predictions)
            if secondary is not None:
                secondary.collect(replace(sample, mask=sample.mask2), predictions)
        primary.export()
        if secondary is not None:
            secondary.export()
        stage.rename(out)
    except BaseException:
        shutil.rmtree(stage)
        raise
    print(f"Results: {out}", flush=True)


if __name__ == "__main__":
    main()
