"""Export inventory, observed results and figures to LaTeX."""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

import config as cfg
from evaluation.comparison import compare_runs, comparison_figure, example_figure, learning_curves
from report_diagrams import generate

DISPLAY = {"resnet18": "ResNet18", "densenet121": "DenseNet121", "unet": "U-Net",
           "attention_unet": "Attention U-Net", "classical": "Seuil FLAIR",
           "cls_only": "Classifieur seul", "cam_only": "Grad-CAM seul",
           "cls_or_cam": "Piste B (OU)", "late_fusion": "Fusion tardive"}


def num(value, digits=3):
    if pd.isna(value):
        return r"\textemdash{}"
    return f"{value:.{digits}f}".replace(".", ",")


def table_row(*values):
    return " & ".join(map(str, values)) + r" \\"


def macro(name, value):
    return r"\newcommand{" + "\\" + name + "}{" + value + "}\n"


def inventories(cache):
    rows = []
    diagnoses = []
    for dataset in ("A", "B"):
        frame = pd.read_csv(cache / dataset / "scan_counts.csv")
        for split, group in frame.groupby("split", sort=False):
            if dataset == "A":
                tag = {"train": "Train A", "val": "Val A", "test": "Test A"}[split]
                references = [(tag, 1)]
            else:
                references = [("ISBI B / expert 1", 1), ("ISBI B / expert 2", 2)]
            for name, index in references:
                total = group.select_dtypes("number").sum()
                rank = {"Train A": 0, "Val A": 1, "Test A": 2, "ISBI B / expert 1": 3,
                        "ISBI B / expert 2": 4}[name]
                rows.append((rank, table_row(name, group.patient_id.nunique(), len(group),
                             int(total.kept_slices), int(total[f"positive_mask{index}"]),
                             int(total[f"negative_mask{index}"]))))
                diagnoses.append((rank, table_row(name, int(total.native_axial_slices),
                                  int(total.filtered_slices), int(total[f"positive_filtered_mask{index}"]),
                                  int(total[f"positive_lost_resize_mask{index}"]))))
    return ("\n".join(text for _, text in sorted(rows)), "\n".join(text for _, text in sorted(diagnoses)))


def preprocessing_figure(cache, folder):
    manifest = pd.read_csv(cache / "A" / "manifest.csv")
    train = manifest[(manifest.split == "train") & (manifest.lesion_area_mask1 > 40)].copy()
    if train.empty:
        train = manifest[manifest.split == "train"].copy()
    row = train.iloc[(train.lesion_area_mask1 - 150).abs().argmin()]
    image, brain, truth = (np.load(cache / "A" / f"{row.scan_key}_{suffix}.npy", mmap_mode="r")[row.cache_index]
                           for suffix in ("flair", "brain", "mask1"))
    fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.55), layout="constrained")
    for ax, title in zip(axes, ("FLAIR normalisée", "Zone de normalisation", "Annotation experte")):
        ax.imshow(image, cmap="gray", vmin=-2, vmax=4)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    for ax, mask, color in zip(axes[1:], (brain, truth), ("#35c1e5", "#6dffc1")):
        ax.imshow(np.ma.masked_equal(mask, 0), cmap=ListedColormap([color]), vmin=0, vmax=1, alpha=.52)
    fig.savefig(folder / "exemple_pretraitement.png", dpi=210, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def observed(run, folder):
    targets = {"A": run / "test_A" / "mask1", "B1": run / "external_B" / "mask1",
               "B2": run / "external_B" / "mask2"}
    names = {"A": "Test A", "B1": "ISBI expert 1", "B2": "ISBI expert 2"}
    classes, matrices, pixels, cams, triage, ablation, regions = [], [], [], [], [], [], []
    result_macros = {}
    metric_labels = {"pixel_dice": "Dice", "pixel_iou": "IoU",
                     "pixel_precision": "Précision", "pixel_recall": "Rappel"}
    train = []
    epochs = []
    tied_models = []
    for model in ("resnet18", "densenet121", "unet", "attention_unet"):
        settings = run / "models" / f"{model}.json"
        if settings.exists():
            spec = json.loads(settings.read_text(encoding="utf-8"))
            epochs.append(spec["epochs"])
            hist = pd.read_csv(settings.with_suffix(".csv"))
            best = hist.loc[hist.val_score.idxmax()]
            if len(hist) > 1 and hist.val_score.nunique() == 1:
                tied_models.append(DISPLAY[model])
            hardware = "GPU" if spec["device"].startswith("cuda") else "CPU"
            train.append(table_row(DISPLAY[model], hardware, spec["epochs"], spec["batch"],
                                   int(best.epoch), num(best.val_score)))
    if len(epochs) == 4 and set(epochs) == {1}:
        result_macros["PorteeRun"] = (
            "L’expérience présentée est une première exécution sur CPU. Chaque réseau a été "
            "entraîné pendant une époque, avec toutes les coupes de Train A. Les résultats "
            "dépendent de cette durée d’apprentissage et d’un seul tirage de patients."
        )
    elif len(epochs) == 4 and len(set(epochs)) == 1:
        result_macros["PorteeRun"] = (
            f"Chaque réseau a parcouru Train A pendant {epochs[0]} époques. "
            "L’époque indiquée dans le tableau est celle du checkpoint sélectionné sur Val A. "
            "Les mesures de test utilisent ce checkpoint et les seuils calibrés sur Val A."
        )
        if tied_models:
            result_macros["PorteeRun"] += (
                " Pour " + ", ".join(tied_models)
                + ", toutes les époques ont obtenu le même score de sélection. "
                "La règle de départage retient le premier checkpoint."
            )
    for tag, path in targets.items():
        if not (path / "summary.json").exists():
            continue
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        for model, m in summary["classification"].items():
            classes.append(table_row(names[tag], DISPLAY[model], *(num(m[k], 3) for k in (
                "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc"))))
            matrices.append(table_row(names[tag], DISPLAY[model], *(m[k] for k in ("tn", "fp", "fn", "tp"))))
        for model, m in summary["gradcam"].items():
            cams.append(table_row(names[tag], DISPLAY[model], num(m["positive_mean_EI"]),
                                  num(m["positive_mean_relative_EI"], 2), num(m["positive_mean_IoU"]),
                                  m["positive_null"]))
        pixel = pd.read_csv(path / "pixel_summary.csv")
        detail = []
        index = pixel[pixel.model == "unet"].set_index(["cohort", "unit", "metric"])
        for cohort, label in (("all", "Toutes"), ("positive", "Positives")):
            for metric, metric_label in metric_labels.items():
                def interval(unit):
                    key = (cohort, unit, metric)
                    if key not in index.index:
                        return num(None)
                    row = index.loc[key]
                    return f'{num(row["mean"])} [{num(row.ci95_low)} à {num(row.ci95_high)}]'
                detail.append(table_row(label, metric_label, interval("slice"), interval("patient")))
        detail_key = {"A": "DetailsA", "B1": "DetailsBUn", "B2": "DetailsBDeux"}[tag]
        result_macros[detail_key] = "\n".join(detail)
        for model in ("classical", "unet", "attention_unet"):
            p = pixel[(pixel.model == model) & (pixel.metric == "pixel_dice")].set_index(["cohort", "unit"])
            positive = p.loc[("positive", "patient")]
            ci = "[" + num(positive.ci95_low) + " ; " + num(positive.ci95_high) + "]"
            pixels.append(table_row(names[tag], DISPLAY[model], num(p.loc[("all", "slice"), "mean"]),
                                   num(p.loc[("positive", "slice"), "mean"]), num(positive["mean"]), ci))
        t = summary["triage"]
        triage.append(table_row(names[tag], t["review_limit"], t["reviewed"], t["errors_caught"],
                                t["total_presence_errors"], num(t["error_capture"])))
        base = pd.read_csv(path / "ablation.csv").set_index("model")
        for model in ("unet", "cls_only", "cam_only", "cls_or_cam", "late_fusion"):
            row = base.loc[model]
            ablation.append(table_row(names[tag], DISPLAY[model], num(row.positive_mean_dice),
                                      int(row.changed_slices_vs_unet), int(row.detected_small),
                                      int(row.missed_regions), int(row.fp_regions)))
        counts = pd.read_csv(path / "region_summary.csv").set_index("model").loc["unet"]
        regions.append(table_row(names[tag], *(f'{int(counts[f"detected_{b}"])}/{int(counts[f"gt_{b}"])}'
                                                    for b in ("small", "medium", "large")),
                                 num(counts.region_recall)))
        master = pd.read_csv(path / "master_slices.csv", usecols=["unet_pred_non_empty"])
        empty_masks = len(master) - int(master.unet_pred_non_empty.sum())
        if tag == "A":
            best_classifier = max(summary["classification"], key=lambda k: summary["classification"][k]["f1"])
            standard = base.loc[["classical", "unet", "attention_unet"]]
            best_segmenter = standard.positive_mean_dice.idxmax()
            changes = int(base.loc["cls_or_cam"].changed_slices_vs_unet)
            best_name = "le seuillage FLAIR" if best_segmenter == "classical" else DISPLAY[best_segmenter]
            changes_note = ("La piste B n’a modifié aucune coupe sur ce test." if changes == 0 else
                            f"La piste B modifie {changes} coupes sur ce test.")
            result_macros["ResumeResultats"] = (
                f"Sur le test interne, le meilleur F1 est de "
                f"{num(summary['classification'][best_classifier]['f1'])} avec {DISPLAY[best_classifier]}. "
                f"En segmentation, le meilleur Dice sur les coupes positives vaut "
                f"{num(base.loc[best_segmenter].positive_mean_dice)} avec {best_name}. "
                f"{changes_note}"
            )
            result_macros["AnalyseSegA"] = (
                f"Sur Test A, le seuil FLAIR obtient un Dice de "
                f"{num(base.loc['classical'].positive_mean_dice)} sur les coupes positives. "
                f"U-Net obtient {num(base.loc['unet'].positive_mean_dice)} et Attention U-Net "
                f"obtient {num(base.loc['attention_unet'].positive_mean_dice)}."
            )
            result_macros["AnalyseRevueA"] = (
                f"La piste A repère {t['errors_caught']} des {t['total_presence_errors']} coupes "
                f"avec une erreur de présence sur Test A. "
                f"U-Net produit un masque non vide sur {len(master) - empty_masks} des {len(master)} coupes. "
                "La piste B s’applique uniquement aux masques vides."
            )
            for source, dest in (("courbes_classification", "classification_A"),
                                  ("erreurs_croisees", "erreurs_A")):
                shutil.copy2(path / "figures" / f"{source}.pdf", folder / f"{dest}.pdf")
            examples = pd.read_csv(path / "examples.csv").set_index("figure")
            for case in ("region_recuperee", "faux_negatif", "faux_positif", "correct"):
                image = path / "figures" / f"{case}.pdf"
                if image.exists():
                    shutil.copy2(image, folder / "exemple_predictions.pdf")
                    example = examples.loc[case]
                    meaning = {"TP": "vrai positif", "FP": "faux positif",
                               "FN": "faux négatif", "TN": "vrai négatif"}[example.classification]
                    result_macros["AnalyseExemple"] = (
                        f"Dans cet exemple, ResNet18 donne un {meaning} avec une probabilité de "
                        f"{num(example.cls_prob)}. Le Dice de U-Net vaut {num(example.pixel_dice)} "
                        f"et la part de l’énergie de Grad-CAM dans l’annotation vaut {num(example.gradcam_EI, 4)}."
                    )
                    break
            a = summary["classification"]["resnet18"]
            b = base.loc["cls_or_cam"]
            d = summary["classification"]["densenet121"]
            result_macros["AnalyseA"] = (
                f"Sur Test A, ResNet18 obtient un F1 de {num(a['f1'])} et une aire ROC de {num(a['roc_auc'])}. "
                f"DenseNet121 obtient un F1 de {num(d['f1'])} et une aire ROC de {num(d['roc_auc'])}. "
                f"Au seuil fixé sur Val A, les deux réseaux manquent respectivement {a['fn']} et {d['fn']} coupes positives."
            )
            result_macros["AnalyseAjoutsA"] = (
                f"Après application de la piste B sur le test interne, on compte "
                f"{int(b.missed_regions)} régions manquées et {int(b.fp_regions)} faux positifs de région."
            )
        if tag == "B1":
            a = summary["classification"]["resnet18"]
            b = base.loc["cls_or_cam"]
            baseline = base.loc["unet"]
            result_macros["AnalyseB"] = (
                f"Sur ISBI avec l’expert 1, ResNet18 obtient un F1 de {num(a['f1'])}. "
                f"Le Dice de U-Net sur les coupes positives vaut {num(baseline.positive_mean_dice)}. "
                f"U-Net seul détecte {int(baseline.detected_small)} petites régions et la piste B en détecte "
                f"{int(b.detected_small)} au total. U-Net produit un masque non vide sur {len(master) - empty_masks} "
                f"des {len(master)} coupes. Le nombre de patients externes limite la précision des estimations."
            )
    sanity = []
    if (run / "val_gradcam_sanity.csv").exists():
        frame = pd.read_csv(run / "val_gradcam_sanity.csv")
        for model, group in frame.groupby("model", sort=False):
            sanity.append(table_row(DISPLAY[model], len(group), group.spearman.notna().sum(), num(group.spearman.median()),
                                    num(group.trained_EI.mean()), num(group.randomized_EI.mean())))
    rowsets = {"ClassificationRows": classes, "ConfusionRows": matrices, "DiceRows": pixels, "CamRows": cams, "TriageRows": triage,
               "AblationRows": ablation, "RegionRows": regions, "SanityRows": sanity, "TrainRows": train}
    result_macros.update({k: "\n".join(v) for k, v in rowsets.items()})
    if (run / "frozen.json").exists():
        policy = json.loads((run / "frozen.json").read_text(encoding="utf-8"))
        segmenters = policy["segmenters"]
        cls = policy["classifiers"]
        collaboration = policy["collaboration"]
        result_macros["FrozenParams"] = (
            f"Sur Val A, les seuils de décision retenus sont {num(cls['resnet18']['theta'], 2)} pour ResNet18 "
            f"et {num(cls['densenet121']['theta'], 2)} pour DenseNet121. Le seuil de U-Net vaut "
            f"{num(segmenters['unet']['threshold'], 2)}. La piste B utilise un seuil bas de "
            f"{num(collaboration['strategies']['cls_or_cam']['low'], 3)} et un seuil de concentration de "
            f"{num(collaboration['strategies']['cls_or_cam']['focal'], 2)}."
        )
    return result_macros



def comparison_macros(baseline, run, cache, folder):
    results = compare_runs(baseline, run)
    if any(meta["epochs"] != 1 for meta, _ in results["original_training"].values()):
        raise ValueError("The reference experiment must contain one epoch per model")
    if any(meta["epochs"] != 10 for meta, _ in results["training"].values()):
        raise ValueError("The comparison requires ten completed epochs per model")

    def changed(value):
        return f"{value:+.3f}".replace(".", ",") if pd.notna(value) and value else num(value)

    classes = [table_row(r["cohort"], DISPLAY[r["model"]], num(r["f1_before"]), num(r["f1_after"]),
                         changed(r["f1_delta"]), num(r["roc_before"]), num(r["roc_after"]))
               for r in results["classification"]]
    segmenters = [table_row(r["cohort"], DISPLAY[r["model"]], num(r["dice_before"]), num(r["dice_after"]),
                            changed(r["dice_delta"]),
                            f"[{num(r['ci95_low'])} à {num(r['ci95_high'])}]",
                            num(r["region_recall_after"]))
                  for r in results["segmentation"]]
    cameras = [table_row(r["cohort"], DISPLAY[r["model"]], num(r["ei_before"]), num(r["ei_after"]),
                         num(r["relative_ei_before"], 2), num(r["relative_ei_after"], 2))
               for r in results["gradcam"]]
    collaboration = [table_row(r["cohort"], "1" if r["run"] == "before" else "10",
                               f"{r['review_caught']}/{r['review_total']}", num(r["review_capture"]),
                               r["changed_slices"], r["extra_small_regions"], r["extra_fp_regions"])
                     for r in results["collaboration"]]

    stats = pd.DataFrame(results["segmentation"]).set_index(["cohort", "model"])
    a, b = stats.loc[("Test A", "unet")], stats.loc[("ISBI expert 1", "unet")]
    prose = (
        f"Pour U-Net, le Dice moyen par patient sur les coupes positives passe de "
        f"{num(a.dice_before)} à {num(a.dice_after)} sur Test A et de "
        f"{num(b.dice_before)} à {num(b.dice_after)} sur ISBI avec l’expert 1. "
        "L’intervalle apparié tient compte du fait que les deux modèles sont évalués sur les mêmes patients."
    )
    pairs = [(results["original_training"][m][0], meta)
             for m, (meta, _) in results["training"].items()]
    device_changes = [DISPLAY[m] for m, (meta, _) in results["training"].items()
                      if results["original_training"][m][0]["device"] != meta["device"]]
    def mixed_precision(meta):
        return meta["device"].startswith("cuda") and not meta["no_amp"]

    same_batch = all(old["batch"] == new["batch"] for old, new in pairs)
    same_precision = all(mixed_precision(old) == mixed_precision(new) for old, new in pairs)
    if device_changes:
        hardware_note = (
            "Le matériel de calcul change pour " + ", ".join(device_changes) + ". "
            + ("La taille des lots est identique dans les deux expériences. " if same_batch else "")
            + ("La précision numérique est la même. " if same_precision else "")
            + "Les écarts décrivent ces deux exécutions sur une seule répartition des patients."
        )
    else:
        hardware_note = "Les mesures portent sur une seule répartition des patients et une seule graine."
    resnet_a = next(r for r in results["classification"] if r["cohort"] == "Test A" and r["model"] == "resnet18")
    class_note = ""
    if resnet_a["roc_after"] > resnet_a["roc_before"] and resnet_a["f1_delta"] < 0:
        class_note = (
            "Sur Test A, l’aire ROC de ResNet18 augmente légèrement et son F1 baisse. "
            "L’aire ROC résume le classement des coupes sur la gamme des seuils. "
            "Le F1 correspond à une décision au seuil fixé sur Val A."
        )
    review_a = next(r for r in results["collaboration"] if r["cohort"] == "Test A" and r["run"] == "after")
    review_note = (
        f"Sur Test A, la piste B réexamine et modifie {review_a['changed_slices']} coupes. "
        f"Elle ajoute {review_a['extra_small_regions']} petites régions détectées et "
        f"{review_a['extra_fp_regions']} régions faussement détectées."
    )
    for key in ("classification", "segmentation", "gradcam", "collaboration"):
        pd.DataFrame(results[key]).to_csv(run / f"comparaison_1_10_{key}.csv", index=False)
    learning_curves(results["training"], DISPLAY, folder)
    comparison_figure(results, DISPLAY, folder)
    example_figure(baseline, run, cache, folder)
    return {"ComparisonClasses": "\n".join(classes), "ComparisonSegmenters": "\n".join(segmenters),
            "ComparisonCameras": "\n".join(cameras), "ComparisonCollaboration": "\n".join(collaboration),
            "ComparisonDiceText": prose, "ComparisonHardware": hardware_note,
            "ComparisonClassNote": class_note, "ComparisonReviewNote": review_note}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=cfg.CACHE)
    parser.add_argument("--run", type=Path, default=cfg.RUN)
    parser.add_argument("--rapport", type=Path, default=cfg.ROOT.parent / "rapport")
    parser.add_argument("--compare", type=Path, help="Frozen one-epoch experiment to compare with --run")
    args = parser.parse_args()
    folder = args.rapport / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    generate(folder)
    stock, filter_audit = inventories(args.cache)
    preprocessing_figure(args.cache, folder)
    results = observed(args.run, folder)
    if args.compare:
        results.update(comparison_macros(args.compare, args.run, args.cache, folder))
    heading = {"InventoryRows": stock, "FilterRows": filter_audit, **results}
    (args.rapport / "donnees_rapport.tex").write_text(
        "% Produit automatiquement par project/report_assets.py.\n" +
        "".join(macro(key, contents) for key, contents in heading.items()), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
