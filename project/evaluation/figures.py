"""French, reproducible plots for the report and inspection."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.metrics import precision_recall_curve, roc_curve

BLUE = "#24486a"
TEAL = "#167b77"
ORANGE = "#a95430"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#263b49", "axes.titlesize": 12,
                     "svg.fonttype": "none", "pdf.fonttype": 42})


def save(fig, path: Path):
    fig.savefig(path.with_suffix(".png"), dpi=190, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def classification_plots(logs, metrics, folder):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3), layout="constrained")
    axes[0].plot([0, 1], [0, 1], ":", color="#89949c", lw=1)
    for name, frame in logs.items():
        if frame.true_label.nunique() < 2:
            continue
        probs, labels = frame.pred_prob, frame.true_label
        false_pos, true_pos, _ = roc_curve(labels, probs)
        precision, recall, _ = precision_recall_curve(labels, probs)
        color = BLUE if name == "resnet18" else TEAL
        axes[0].plot(false_pos, true_pos, color=color, label=f'{name} · {metrics[name]["roc_auc"]:.3f}')
        axes[1].plot(recall, precision, color=color, label=f'{name} · {metrics[name]["pr_auc"]:.3f}')
    axes[0].set(xlabel="Taux de faux positifs", ylabel="Sensibilité", title="Courbe ROC")
    axes[1].set(xlabel="Rappel", ylabel="Précision", title="Courbe précision-rappel")
    for ax in axes:
        if ax.get_legend_handles_labels()[1]:
            ax.legend(frameon=False, fontsize=8, loc="lower right")
        ax.grid(alpha=.17)
    save(fig, folder / "courbes_classification")

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), layout="constrained")
    for ax, (name, m) in zip(axes, metrics.items()):
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(cm, cmap="Blues")
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, str(value), ha="center", va="center",
                    color="white" if value > cm.max() / 2 else BLUE, fontweight="bold")
        ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Prédiction", ylabel="Annotation", title=name)
    save(fig, folder / "matrices_confusion")


def cross_plot(cross, folder):
    frame = cross.set_index("cls_error_type").reindex(["TP", "FP", "FN", "TN"], fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), layout="constrained")
    axes[0].bar(frame.index, frame.slices, color=BLUE)
    axes[0].set(title="Coupes par résultat du classifieur", ylabel="Nombre de coupes")
    axes[1].bar(frame.index, frame.missed_regions_per_slice, label="Manquées", color=ORANGE)
    axes[1].bar(frame.index, frame.fp_regions_per_slice, bottom=frame.missed_regions_per_slice,
                label="Faux positifs", color=TEAL)
    axes[1].set(title="Erreurs de segmentation", ylabel="Régions par coupe")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    save(fig, folder / "erreurs_croisees")


def overlay(ax, image, mask, color):
    ax.imshow(image, cmap="gray", vmin=-2, vmax=4)
    ax.imshow(np.ma.masked_where(~mask, mask), cmap=ListedColormap([color]), vmin=0, vmax=1, alpha=.7)


def case_plot(image, truth, cam, pred, repaired, title, path):
    fig, axes = plt.subplots(1, 6, figsize=(12, 2.5), layout="constrained")
    axes[0].imshow(image, cmap="gray", vmin=-2, vmax=4)
    overlay(axes[1], image, truth, "#44e4b0")
    axes[2].imshow(image, cmap="gray", vmin=-2, vmax=4)
    axes[2].imshow(np.ma.masked_less_equal(cam, 0), cmap="magma", vmin=0, vmax=1, alpha=.58)
    overlay(axes[3], image, pred, "#4cb8fd")
    overlay(axes[4], image, pred & ~truth, "#ffd55c")
    axes[4].imshow(np.ma.masked_where(~(truth & ~pred), truth & ~pred),
                   cmap=ListedColormap(["#e9556f"]), vmin=0, vmax=1, alpha=.85)
    overlay(axes[5], image, repaired, "#4cb8fd")
    added = repaired & ~pred
    axes[5].imshow(np.ma.masked_where(~added, added), cmap=ListedColormap(["#c3ea55"]),
                   vmin=0, vmax=1, alpha=.8)
    titles = ["FLAIR", "Annotation", "Grad-CAM", "U-Net", "FP (jaune) / FN (rose)", "Piste B"]
    for ax, label in zip(axes, titles):
        ax.set_title(label, fontsize=9)
        ax.axis("off")
    if title:
        fig.suptitle(title, color=BLUE, fontsize=12)
    save(fig, path)
