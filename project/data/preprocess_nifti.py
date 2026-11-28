"""Discover paired FLAIR/masks and write an auditable, patient-split slice cache."""
import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy import ndimage as ndi

import config as cfg


@dataclass(frozen=True)
class Scan:
    patient: str
    exam: str
    flair: Path
    masks: tuple[Path, ...]


def discover(root: Path, dataset: str) -> list[Scan]:
    if not root.is_dir():
        raise FileNotFoundError(root)
    scans = []
    if dataset == "A":
        for folder in sorted(root.glob("Patient-*")):
            if not folder.is_dir() or not re.fullmatch(r"Patient-\d+", folder.name):
                continue
            number = folder.name.split("-", 1)[1]
            scans.append(Scan(f"A{int(number):03d}", "01", folder / f"{number}-Flair.nii",
                              (folder / f"{number}-LesionSeg-Flair.nii",)))
    else:
        for folder in sorted(root.glob("training[0-9][0-9]")):
            exams = {}
            for path in sorted(folder.rglob("*")):
                match = re.fullmatch(r"(" + folder.name + r"_(\d+))_(flair_pp|mask[12])\.nii(?:\.gz)?",
                                     path.name, flags=re.IGNORECASE)
                if path.is_file() and match:
                    stem, exam, kind = match.groups()
                    files = exams.setdefault(exam, {})
                    if kind.lower() in files:
                        raise ValueError(f"Duplicate {kind} for {stem}")
                    files[kind.lower()] = path
            for exam, files in sorted(exams.items()):
                if set(files) != {"flair_pp", "mask1", "mask2"}:
                    raise ValueError(f"Incomplete ISBI exam {folder.name}/{exam}")
                scans.append(Scan(f"B{int(folder.name[-2:]):03d}", exam, files["flair_pp"],
                                  (files["mask1"], files["mask2"])))
    if not scans:
        raise ValueError(f"No scans found for dataset {dataset} at {root}")
    if len({(s.patient, s.exam) for s in scans}) != len(scans):
        raise ValueError("Duplicate patient/exam identifier")
    for scan in scans:
        for path in (scan.flair, *scan.masks):
            if not path.is_file():
                raise FileNotFoundError(path)
    return scans


def assign_splits(scans: list[Scan], dataset: str) -> dict[str, str]:
    patients = sorted({scan.patient for scan in scans})
    if dataset == "B":
        return dict.fromkeys(patients, "external")
    if len(patients) < 3:
        raise ValueError("A needs at least three distinct patients")
    train_fraction, val_fraction, _ = cfg.SPLIT_FRACTIONS
    n_val = max(1, round(len(patients) * val_fraction))
    n_train = min(len(patients) - n_val - 1, max(1, round(len(patients) * train_fraction)))
    people = np.random.default_rng(cfg.SEED).permutation(patients)
    return {str(patient): split for patient, split in zip(
        people, ["train"] * n_train + ["val"] * n_val + ["test"] * (len(people) - n_train - n_val)
    )}


def load_aligned(scan: Scan) -> tuple[np.ndarray, list[np.ndarray], int]:
    flair = nib.as_closest_canonical(nib.load(scan.flair))
    if len(flair.shape) != 3 or nib.aff2axcodes(flair.affine) != ("R", "A", "S"):
        raise ValueError(f"Invalid canonical FLAIR: {scan.flair}")
    array = flair.get_fdata(dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite intensity: {scan.flair}")
    masks = []
    aligned = 0
    for path in scan.masks:
        label = nib.as_closest_canonical(nib.load(path))
        if len(label.shape) != 3:
            raise ValueError(f"Expected a 3D mask: {path}")
        data = label.get_fdata(dtype=np.float32)
        if not np.isfinite(data).all() or (data < 0).any():
            raise ValueError(f"Invalid mask intensity: {path}")
        if label.shape != flair.shape or not np.allclose(label.affine, flair.affine, atol=1e-3):
            binary = nib.Nifti1Image((data > 0).astype(np.uint8), label.affine)
            data = np.asarray(resample_from_to(binary, (flair.shape, flair.affine), order=0).dataobj)
            if (binary.dataobj > 0).any() and not data.any():
                raise ValueError(f"Mask had no overlap with FLAIR grid: {path}")
            aligned += 1
        masks.append(data > 0)
    return array, masks, aligned


def brain_mask(volume: np.ndarray) -> tuple[np.ndarray, float]:
    positive = volume[volume > 0]
    if positive.size == 0:
        raise ValueError("FLAIR volume has no positive signal")
    threshold = float(np.percentile(positive, 99) * cfg.BRAIN_P99_FRACTION)
    labels, count = ndi.label(volume >= threshold, structure=ndi.generate_binary_structure(3, 1))
    if count == 0:
        raise ValueError("FLAIR volume has no brain foreground")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    brain = labels == sizes.argmax()
    for z in range(brain.shape[-1]):
        brain[..., z] = ndi.binary_fill_holes(brain[..., z])
    return brain, threshold


def resize_axial(array: np.ndarray, order: int) -> np.ndarray:
    # Rows run anterior to posterior, columns rightward in the canonical grid.
    axial = array.T[::-1]
    zoom = tuple(cfg.SIZE / length for length in axial.shape)
    return ndi.zoom(axial, zoom, order=order, prefilter=False, mode="nearest", grid_mode=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def convert(scan: Scan, split: str, dataset: str, target: Path) -> tuple[list[dict], dict]:
    volume, masks, resampled = load_aligned(scan)
    brain, threshold = brain_mask(volume)
    tissue = volume[brain]
    std = float(np.std(tissue, dtype=np.float64))
    if std <= 1e-8:
        raise ValueError(f"Constant FLAIR foreground: {scan.flair}")
    normalized = (volume - float(np.mean(tissue, dtype=np.float64))) / std
    normalized[~brain] = 0
    keep = brain.mean(axis=(0, 1)) >= cfg.MIN_BRAIN_SLICE_FRACTION
    indices = np.flatnonzero(keep)
    if indices.size == 0:
        raise ValueError(f"No brain slices retained: {scan.flair}")
    native_positive = [m.any(axis=(0, 1)) for m in masks]
    stem = f"{scan.patient}_{scan.exam}"
    shape = (len(indices), cfg.SIZE, cfg.SIZE)
    images = np.lib.format.open_memmap(target / f"{stem}_flair.npy", mode="w+", dtype=np.float32, shape=shape)
    brains = np.lib.format.open_memmap(target / f"{stem}_brain.npy", mode="w+", dtype=np.uint8, shape=shape)
    labels = [np.lib.format.open_memmap(target / f"{stem}_mask{j}.npy",
                                       mode="w+", dtype=np.uint8, shape=shape)
              for j in range(1, len(masks) + 1)]
    rows = []
    for index, z in enumerate(indices):
        images[index] = resize_axial(normalized[..., z], order=1)
        brains[index] = resize_axial(brain[..., z], order=0)
        area = []
        for annot, mask in zip(labels, masks):
            annot[index] = resize_axial(mask[..., z], order=0)
            area.append(int(np.count_nonzero(annot[index])))
        rows.append({"dataset": dataset, "split": split, "patient_id": scan.patient,
                     "exam_id": scan.exam, "slice_id": f"{scan.exam}:{z:03d}",
                     "z_index": int(z), "scan_key": stem, "cache_index": index,
                     "lesion_area_mask1": area[0], "lesion_area_mask2": area[1] if len(area) == 2 else "",
                     "label_mask1": int(area[0] > 0), "label_mask2": int(area[1] > 0) if len(area) == 2 else ""})
    for mmap in (images, brains, *labels):
        mmap.flush()
    audit = {"dataset": dataset, "split": split, "patient_id": scan.patient, "exam_id": scan.exam,
             "native_axial_slices": int(keep.size), "kept_slices": len(rows), "filtered_slices": int((~keep).sum()),
             "intensity_threshold_native": round(threshold, 5), "masks_spatially_resampled": resampled}
    for index in range(2):
        j = index + 1
        audit[f"positive_mask{j}"] = sum(r[f"label_mask{j}"] for r in rows) if index < len(masks) else ""
        audit[f"negative_mask{j}"] = len(rows) - audit[f"positive_mask{j}"] if index < len(masks) else ""
        audit[f"positive_filtered_mask{j}"] = int((native_positive[index] & ~keep).sum()) if index < len(masks) else ""
        audit[f"positive_lost_resize_mask{j}"] = sum(
            bool(native_positive[index][r["z_index"]]) and not r[f"label_mask{j}"] for r in rows
        ) if index < len(masks) else ""
    return rows, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["A", "B"], required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--cache", type=Path, default=cfg.CACHE)
    args = parser.parse_args()
    root = args.raw or (cfg.RAW_A if args.dataset == "A" else cfg.RAW_B)
    scans = discover(root, args.dataset)
    splits = assign_splits(scans, args.dataset)
    args.cache.mkdir(parents=True, exist_ok=True)
    output = args.cache / args.dataset
    if output.exists():
        raise FileExistsError(f"Cache already exists: {output}. Use another --cache directory for a new run.")
    staging = Path(tempfile.mkdtemp(prefix=f".{args.dataset}-", dir=args.cache))
    try:
        write_csv(staging / "patient_splits.csv", [
            {"patient_id": patient, "split": split} for patient, split in sorted(splits.items())
        ])
        manifest = []
        counts = []
        for scan in scans:
            rows, audit = convert(scan, splits[scan.patient], args.dataset, staging)
            manifest.extend(rows)
            counts.append(audit)
            print(f"{scan.patient}/{scan.exam}: {len(rows)} slices", flush=True)
        write_csv(staging / "manifest.csv", manifest)
        write_csv(staging / "scan_counts.csv", counts)
        metadata = {
            "version": cfg.PREPROCESS_VERSION, "dataset": args.dataset, "seed": cfg.SEED,
            "image_size": cfg.SIZE, "brain_p99_fraction": cfg.BRAIN_P99_FRACTION,
            "min_brain_slice_fraction": cfg.MIN_BRAIN_SLICE_FRACTION,
            "manifest_sha256": hashlib.sha256((staging / "manifest.csv").read_bytes()).hexdigest(),
            "split_sha256": hashlib.sha256((staging / "patient_splits.csv").read_bytes()).hexdigest(),
        }
        (staging / "preprocessing.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging)
        raise
    print(f"{args.dataset}: {len(splits)} patients, {len(scans)} exams, {len(manifest)} slices.", flush=True)


if __name__ == "__main__":
    main()
