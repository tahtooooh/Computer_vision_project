"""Shared slice interface for classification, explainability and segmentation."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

import config as cfg


def preprocessing_signature(folder: Path) -> dict:
    metadata = json.loads((folder / "preprocessing.json").read_text(encoding="utf-8"))
    for file, field in (("manifest.csv", "manifest_sha256"), ("patient_splits.csv", "split_sha256")):
        if hashlib.sha256((folder / file).read_bytes()).hexdigest() != metadata[field]:
            raise ValueError(f"Modified preprocessing index: {folder / file}")
    return metadata


class Slices(Dataset):
    """Read memory-mapped slices; only Train A receives paired flips/rotations."""

    def __init__(self, cache: Path, dataset: str, split: str, *, augment: bool = False,
                 reference: int = 1, return_aux: bool = False):
        if split not in ({"train", "val", "test"} if dataset == "A" else {"external"}):
            raise ValueError(f"Invalid split {dataset}/{split}")
        if augment and (dataset, split) != ("A", "train"):
            raise ValueError("Augmentation is restricted to Train A")
        if reference not in ((1,) if dataset == "A" else (1, 2)):
            raise ValueError(f"Unknown reference {dataset}/{reference}")
        self.folder = cache / dataset
        meta = preprocessing_signature(self.folder)
        if meta["dataset"] != dataset or meta["image_size"] != cfg.SIZE:
            raise ValueError(f"Incompatible preprocessing cache: {self.folder}")
        with (self.folder / "patient_splits.csv").open(newline="", encoding="utf-8") as stream:
            assignments = list(csv.DictReader(stream))
        split_map = {row["patient_id"]: row["split"] for row in assignments}
        if len(split_map) != len(assignments):
            raise ValueError("Duplicate patient in split index")
        with (self.folder / "manifest.csv").open(newline="", encoding="utf-8") as stream:
            all_rows = list(csv.DictReader(stream))
        if any(row["dataset"] != dataset or split_map.get(row["patient_id"]) != row["split"]
               for row in all_rows):
            raise ValueError("Patient split mismatch in slice manifest")
        self.rows = [row for row in all_rows if row["split"] == split]
        if not self.rows:
            raise ValueError(f"No slices for {dataset}/{split}")
        self.augment = augment
        self.reference = reference
        self.return_aux = return_aux
        self.maps = {}

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def labels(self) -> list[int]:
        return [int(row[f"label_mask{self.reference}"]) for row in self.rows]

    def _read(self, row: dict, kind: str) -> np.ndarray:
        key = (row["scan_key"], kind)
        if key not in self.maps:
            self.maps[key] = np.load(self.folder / f"{key[0]}_{key[1]}.npy",
                                     mmap_mode="r", allow_pickle=False)
        return np.array(self.maps[key][int(row["cache_index"])], copy=True)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = torch.from_numpy(self._read(row, "flair"))[None]
        mask = torch.from_numpy(self._read(row, f"mask{self.reference}"))[None].float()
        if self.augment:
            if torch.rand(()) < 0.5:
                image, mask = image.flip(-1), mask.flip(-1)
            k = int(torch.randint(-1, 2, ())) if torch.rand(()) < 0.15 else 0
            image, mask = image.rot90(k, (-2, -1)), mask.rot90(k, (-2, -1))
        metadata = {key: row[key] for key in ("dataset", "split", "patient_id", "exam_id", "slice_id")}
        if self.return_aux:
            metadata["brain"] = torch.from_numpy(self._read(row, "brain")).bool()
            if row["dataset"] == "B":
                metadata["mask2"] = torch.from_numpy(self._read(row, "mask2")).bool()
        return image, mask, torch.tensor(float(row[f"label_mask{self.reference}"])), metadata
