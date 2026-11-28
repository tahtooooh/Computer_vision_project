# Multiple sclerosis lesion analysis on FLAIR MRI

This computer vision project studies two tasks on axial brain MRI slices. ResNet18 and DenseNet121 classify slices as with or without annotated lesions. U-Net and Attention U-Net predict lesion masks, with a FLAIR intensity threshold as a baseline. Grad-CAM highlights evidence used by the classifiers, and a disagreement rule flags slices for review.

[Notebook with saved results and Python code](project/Projet_SEP.ipynb) · [Internal test results](#internal-test-results) · [Reproduce locally](#reproduce-locally)

## Internal test results

The charts compare runs with budgets of **1 and 10 epochs**. Both use the same patient split. For each run, the checkpoint and thresholds were selected on validation patients before evaluation on **Test A** (9 patients, 229 slices).

### Slice classification

![Horizontal bar chart of F1 scores after 1 and 10 epochs for ResNet18 and DenseNet121 on Test A](docs/figures/test-a-classification.png)

| Model | F1 (1 epoch) | F1 (10 epochs) | ROC AUC (1 epoch) | ROC AUC (10 epochs) |
|:--|--:|--:|--:|--:|
| ResNet18 | 0.825 | 0.814 | 0.892 | 0.894 |
| DenseNet121 | 0.868 | 0.874 | 0.885 | 0.927 |

DenseNet121 improved in both F1 and ROC AUC. ResNet18 had a slightly higher ROC AUC and a lower F1 at the chosen threshold.

### Lesion segmentation

![Horizontal bar chart of patient-averaged Dice on positive Test A slices for FLAIR thresholding, U-Net and Attention U-Net](docs/figures/test-a-segmentation.png)

| Method | Dice (1 epoch) | Dice (10 epochs) |
|:--|--:|--:|
| FLAIR threshold | 0.072 | 0.072 |
| U-Net | 0.030 | 0.407 |
| Attention U-Net | 0.011 | 0.003 |

U-Net gained **0.377 Dice points** on the 0–1 scale (paired 95% bootstrap interval **0.301 to 0.445** for the improvement). This Dice score averages over positive slices within each patient and then gives each patient equal weight. Attention U-Net's validation selection score tied across epochs in the longer run, so its first checkpoint was retained.

### Disagreement review

At a 10% review budget, the disagreement rule flagged 22 presence errors in both runs. The denominator fell from 125 to 70, so the share flagged rose from 17.6% to 31.4%. The mask re-examination rule modified two Test A slices in the longer run, added two false-positive regions, and detected no additional small lesions.

## How the evaluation works

| Step | Implementation |
|:--|:--|
| Split | Split Mendeley patients into training (42), validation (9), and internal test (9) before extracting slices. |
| Prepare inputs | Align NIfTI volumes and masks, normalize intensities in brain tissue, and create 256 × 256 axial FLAIR slices. |
| Train and calibrate | Train on Train A. Select checkpoints, decision thresholds, and collaboration settings on Val A. |
| Evaluate | Apply frozen settings to Test A. Measure slice classification, pixel overlap, region detection, and collaboration. Bootstrap by patient for intervals. |

The charts describe one internal test split with nine held-out patients. Read them as results from that cohort and experiment.

## Reproduce locally

The [Mendeley dataset record](https://data.mendeley.com/datasets/8bctsm8jz7/1) provides the data and its attribution. The repository contains code, documentation, and aggregate internal-test results. Keep NIfTI volumes, masks, caches, case-level outputs, checkpoints, and any ISBI material in your local working environment.

With Python 3.14, install the dependencies from the repository root:

~~~sh
python -m venv .venv
~~~

Activate the environment with `source .venv/bin/activate` on macOS/Linux or `.\.venv\Scripts\Activate.ps1` in PowerShell, then install dependencies:

~~~sh
python -m pip install -r project/requirements.txt
~~~

Run the internal experiment from the `project` directory. Replace `PATH_TO_MENDELEY` with the extracted directory containing the patient folders.

~~~sh
cd project
python -m data.preprocess_nifti --dataset A --raw "PATH_TO_MENDELEY" --cache data/processed
python training.py --cache data/processed --run results/one_epoch --epochs 1 --batch 8 --device cpu
python calibrate.py --cache data/processed --run results/one_epoch --device cpu
python evaluate.py --cache data/processed --run results/one_epoch --dataset A --device cpu

python training.py --cache data/processed --run results/ten_epochs --epochs 10 --batch 8 --device cpu
python calibrate.py --cache data/processed --run results/ten_epochs --device cpu
python evaluate.py --cache data/processed --run results/ten_epochs --dataset A --device cpu
~~~

The first training run can download ImageNet weights. Training time and numerical results can vary with the hardware and environment. The notebook shows the pipeline and the saved public results in French. It also includes an optional full reproduction mode for users with access to both datasets.

## Repository map

| Path | Contents |
|:--|:--|
| [`project/Projet_SEP.ipynb`](project/Projet_SEP.ipynb) | Results and end-to-end Python code in one notebook |
| [`project/data/`](project/data/) | NIfTI preparation and slice loading |
| [`project/models/`](project/models/) | Classifiers, segmenters, and Grad-CAM |
| [`project/evaluation/`](project/evaluation/) and [`project/collaboration/`](project/collaboration/) | Metrics, comparisons, and disagreement rules |
| [`docs/figures/`](docs/figures/) | Aggregate Test A figures used above |

## References

- A. M. Muslim, *Brain MRI Dataset of Multiple Sclerosis with Consensus Manual Lesion Segmentation and Patient Meta Information*, Mendeley Data, version 1, 2022. The public charts summarize model scores obtained from a held-out split of this dataset. [Dataset and attribution](https://data.mendeley.com/datasets/8bctsm8jz7/1)
- O. Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*. [Paper](https://arxiv.org/abs/1505.04597)
- R. R. Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. [Paper](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)
