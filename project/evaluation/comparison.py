"""Compare frozen experiments on identical patients and annotated slices."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as cfg
from evaluation.figures import BLUE, ORANGE, TEAL, overlay, save

COHORTS = {
    "Test A": Path("test_A/mask1"),
    "ISBI expert 1": Path("external_B/mask1"),
    "ISBI expert 2": Path("external_B/mask2"),
}
SLICE_KEY = ["dataset", "split", "reference", "patient_id", "exam_id", "slice_id"]
CLASSIFIERS = ("resnet18", "densenet121")
SEGMENTERS = ("classical", "unet", "attention_unet")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def completed_training(run):
    """Require the declared budget for each trained model and retain every epoch."""
    result = {}
    for model in (*CLASSIFIERS, *SEGMENTERS[1:]):
        metadata = read_json(run / "models" / f"{model}.json")
        history = pd.read_csv(run / "models" / f"{model}.csv")
        if history.epoch.tolist() != list(range(1, metadata["epochs"] + 1)):
            raise ValueError(f"Incomplete training history for {model} in {run}")
        result[model] = metadata, history
    return result


def matched_dice(old, new):
    cols = SLICE_KEY + ["model", "true_class", "pixel_dice"]
    paired = old[cols].merge(new[cols], on=cols[:-1], suffixes=("_before", "_after"),
                             how="outer", validate="one_to_one", indicator=True)
    if not paired["_merge"].eq("both").all():
        raise ValueError("Segmentation results differ in cohort, model or reference labels")
    positives = paired[paired.true_class == 1]
    return positives.groupby(["model", "patient_id"])[["pixel_dice_before", "pixel_dice_after"]].mean()


def paired_difference(patient_scores):
    before = patient_scores.pixel_dice_before.to_numpy()
    after = patient_scores.pixel_dice_after.to_numpy()
    delta = after - before
    if not delta.size:
        return dict.fromkeys(("dice_before", "dice_after", "dice_delta", "ci95_low", "ci95_high"))
    bounds = (None, None)
    if delta.size > 1:
        rng = np.random.default_rng(cfg.SEED)
        sampled = rng.integers(0, delta.size, size=(cfg.BOOTSTRAPS, delta.size))
        bounds = np.quantile(delta[sampled].mean(axis=1), [0.025, 0.975]).tolist()
    return {"dice_before": float(before.mean()), "dice_after": float(after.mean()),
            "dice_delta": float(delta.mean()), "ci95_low": bounds[0], "ci95_high": bounds[1]}


def compare_runs(baseline, run):
    original, current = completed_training(baseline), completed_training(run)
    old_policy = read_json(baseline / "frozen.json")
    new_policy = read_json(run / "frozen.json")
    for field in ("preprocessing_A", "evaluation_protocol", "calibrated_on"):
        if old_policy[field] != new_policy[field]:
            raise ValueError(f"The experiments use different {field} settings")
    if new_policy["calibrated_on"] != "A/val":
        raise ValueError("Both experiments must be calibrated on Val A")
    classifiers, cameras, segmenters, collaboration = [], [], [], []
    for cohort, subfolder in COHORTS.items():
        old, new = baseline / subfolder, run / subfolder
        before, after = (read_json(folder / "summary.json") for folder in (old, new))
        columns = SLICE_KEY + ["true_class", "lesion_pixel_area", "num_gt_regions"]
        inventory = [pd.read_csv(folder / "master_slices.csv", usecols=columns).sort_values(
            SLICE_KEY).reset_index(drop=True) for folder in (old, new)]
        if not inventory[0].equals(inventory[1]):
            raise ValueError(f"Annotated slices differ between runs for {cohort}")
        dice = matched_dice(*(pd.read_csv(folder / "segmentation_slices.csv") for folder in (old, new)))
        old_regions, new_regions = (
            pd.read_csv(folder / "region_summary.csv").set_index("model") for folder in (old, new)
        )
        for model in CLASSIFIERS:
            a, b = before["classification"][model], after["classification"][model]
            classifiers.append({"cohort": cohort, "model": model,
                                "f1_before": a["f1"], "f1_after": b["f1"], "f1_delta": b["f1"] - a["f1"],
                                "roc_before": a["roc_auc"], "roc_after": b["roc_auc"],
                                "fn_before": a["fn"], "fn_after": b["fn"]})
            a_cam, b_cam = before["gradcam"][model], after["gradcam"][model]
            cameras.append({"cohort": cohort, "model": model,
                            "ei_before": a_cam["positive_mean_EI"], "ei_after": b_cam["positive_mean_EI"],
                            "relative_ei_before": a_cam["positive_mean_relative_EI"],
                            "relative_ei_after": b_cam["positive_mean_relative_EI"]})
        for model in SEGMENTERS:
            values = paired_difference(dice.xs(model))
            segmenters.append({"cohort": cohort, "model": model, **values,
                              "region_recall_before": old_regions.loc[model, "region_recall"],
                              "region_recall_after": new_regions.loc[model, "region_recall"]})
        for label, folder, summary in (("before", old, before), ("after", new, after)):
            a = pd.read_csv(folder / "ablation.csv").set_index("model")
            base, combined = a.loc["unet"], a.loc["cls_or_cam"]
            record = {"cohort": cohort, "run": label, "review_capture": summary["triage"]["error_capture"],
                      "review_caught": summary["triage"]["errors_caught"],
                      "review_total": summary["triage"]["total_presence_errors"],
                      "changed_slices": int(combined.changed_slices_vs_unet),
                      "extra_small_regions": int(combined.detected_small - base.detected_small),
                      "extra_fp_regions": int(combined.fp_regions - base.fp_regions)}
            collaboration.append(record)
    return {"classification": classifiers, "gradcam": cameras, "segmentation": segmenters,
            "collaboration": collaboration, "original_training": original, "training": current}


def example_figure(baseline, run, cache, folder):
    """Use the stored FP/FN masks to compare the exact predictions on one Test A slice."""
    primary = COHORTS["Test A"]
    paths = [experiment / primary for experiment in (baseline, run)]
    fields = SLICE_KEY + ["lesion_pixel_area", "pixel_dice"]
    old, new = (pd.read_csv(path / "master_slices.csv", usecols=fields).rename_axis("row").reset_index()
                for path in paths)
    paired = old.merge(new, on=SLICE_KEY + ["lesion_pixel_area"], validate="one_to_one",
                       suffixes=("_before", "_after"))
    positive = paired[paired.lesion_pixel_area > 0]
    visible = positive[positive.lesion_pixel_area >= cfg.SMALL_LIMIT]
    eligible = visible if len(visible) else positive
    if eligible.empty:
        return
    deltas = eligible.pixel_dice_after - eligible.pixel_dice_before
    chosen = eligible.loc[(deltas - deltas.median()).abs().idxmin()]
    manifest = pd.read_csv(cache / "A" / "manifest.csv")
    sample, = list(manifest[(manifest.patient_id == chosen.patient_id) &
                            (manifest.slice_id == chosen.slice_id)].itertuples(index=False))
    files = cache / "A"
    image = np.load(files / f"{sample.scan_key}_flair.npy", mmap_mode="r")[sample.cache_index]
    truth = np.load(files / f"{sample.scan_key}_mask1.npy", mmap_mode="r")[sample.cache_index].astype(bool)

    def prediction(path, index):
        with np.load(path / "unet_pixel_errors.npz") as errors:
            false_positive, false_negative = (
                np.unpackbits(errors[key][index], count=truth.size).reshape(truth.shape).astype(bool)
                for key in ("fp", "fn")
            )
        return (truth & ~false_negative) | false_positive

    masks = [truth, prediction(paths[0], chosen.row_before), prediction(paths[1], chosen.row_after)]
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.55), layout="constrained")
    axes[0].imshow(image, cmap="gray", vmin=-2, vmax=4)
    for ax, mask, color in zip(axes[1:], masks, ("#44e4b0", "#4cb8fd", "#4cb8fd")):
        overlay(ax, image, mask, color)
    titles = ["Coupe FLAIR", "Annotation experte",
              f"U-Net, 1 époque\nDice {chosen.pixel_dice_before:.3f}".replace(".", ","),
              f"U-Net, 10 époques\nDice {chosen.pixel_dice_after:.3f}".replace(".", ",")]
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    save(fig, folder / "comparaison_meme_coupe")


def learning_curves(training, display, folder):
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.1), layout="constrained")
    for ax, names, subtitle in (
        (axes[0], CLASSIFIERS, "Classification · précision moyenne"),
        (axes[1], SEGMENTERS[1:], "Segmentation · Dice positif à 0,50"),
    ):
        for model, color in zip(names, (BLUE, TEAL)):
            _, history = training[model]
            ax.plot(history.epoch, history.val_score, "-o", color=color, markersize=3.5,
                    linewidth=1.55, label=display[model])
            selected = history.loc[history.val_score.idxmax()]
            ax.scatter([selected.epoch], [selected.val_score], s=70, facecolors="none",
                       edgecolors=color, linewidths=1.3, zorder=4)
            ax.set_xticks(history.epoch.unique())
        ax.set(title=subtitle, xlabel="Époque", ylabel="Mesure sur Val A")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=.20)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, folder / "courbes_apprentissage")


def comparison_figure(results, display, folder):
    """Show internal and both external comparisons on the original metric scales."""
    classifiers = pd.DataFrame(results["classification"])
    segmenters = pd.DataFrame(results["segmentation"])
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.5), layout="constrained")
    for ax, frame, methods, prefix, title in (
        (axes[0], classifiers, CLASSIFIERS, "f1", "Classification (F1)"),
        (axes[1], segmenters, SEGMENTERS, "dice", "Segmentation (Dice positif par patient)"),
    ):
        labels = []
        for cohort_index, cohort in enumerate(COHORTS):
            subset = frame[frame.cohort == cohort].set_index("model")
            for model_index, model in enumerate(methods):
                pos = cohort_index * (len(methods) + 1) + model_index
                labels.append((pos, f"{cohort} · {display[model]}"))
                row = subset.loc[model]
                old, new = row[f"{prefix}_before"], row[f"{prefix}_after"]
                ax.plot([old, new], [pos, pos], color="#a5b2bb", lw=1.6, zorder=1)
                ax.scatter(old, pos, s=23, color=ORANGE, zorder=3,
                           label="1 époque" if pos == 0 else None)
                ax.scatter(new, pos, s=26, color=TEAL, marker="D", zorder=4,
                           label="10 époques" if pos == 0 else None)
        ax.set(yticks=[pos for pos, _ in labels], yticklabels=[label for _, label in labels],
               title=title, xlim=(0, 1.02))
        ax.tick_params(axis="y", labelsize=7.6, length=0)
        ax.invert_yaxis()
        ax.set_ylim(labels[-1][0] + 1.55, -.7)
        ax.grid(axis="x", alpha=.19)
        ax.legend(frameon=False, fontsize=7, loc="lower center", ncols=2)
    save(fig, folder / "comparaison_epoques")
