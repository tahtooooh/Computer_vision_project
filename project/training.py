"""Train each architecture on Train A and select its checkpoint on Val A."""
import argparse
import json
import random
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader

import config as cfg
from data.dataset import Slices, preprocessing_signature
from models.classifiers import CLASSIFIERS, classifier
from models.unet import BCEDiceLoss, SEGMENTERS, UNet


def reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.get_num_threads() > 4:
        torch.set_num_threads(4)


def validation(model, loader, device, classification, memory_format=torch.channels_last):
    scores, truths = [], []
    model.eval()
    with torch.inference_mode():
        for image, mask, label, _ in loader:
            logits = model(image.to(device, memory_format=memory_format))
            if classification:
                scores.extend(logits.reshape(-1).sigmoid().cpu().tolist())
                truths.extend(label.tolist())
            else:
                target = mask.to(device).bool().flatten(1)
                predicted = (logits.sigmoid() >= 0.5).flatten(1)
                positive = target.any(dim=1)
                dice = 2 * (predicted & target).sum(1) / (predicted.sum(1) + target.sum(1)).clamp_min(1)
                scores.extend(dice[positive].cpu().tolist())
    if classification:
        if len(set(truths)) != 2:
            raise ValueError("Val A needs positive and negative slices for checkpoint selection")
        return float(average_precision_score(truths, scores))
    if not scores:
        raise ValueError("Val A needs positive slices for checkpoint selection")
    return float(np.mean(scores))


def fit(name, args, device, train, val, signature):
    reproducibility(cfg.SEED)
    ckpt = args.run / "models" / f"{name}.pt"
    history_path = ckpt.with_suffix(".csv")
    if ckpt.exists() or history_path.exists():
        raise FileExistsError(f"Run already contains {name}: {ckpt}")
    train_loader = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                              pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(cfg.SEED))
    val_loader = DataLoader(val, batch_size=args.batch, num_workers=args.workers,
                            pin_memory=device.type == "cuda")
    is_classifier = name in CLASSIFIERS
    if is_classifier:
        model, _ = classifier(name, pretrained=True)
        pos = sum(train.labels)
        neg = len(train) - pos
        if not pos or not neg:
            raise ValueError("Train A needs both classes")
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos, device=device))
    else:
        model = UNet(attention=name == "attention_unet")
        criterion = BCEDiceLoss()
    memory_format = torch.contiguous_format if args.channels_first else torch.channels_last
    model = model.to(device, memory_format=memory_format)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history = []
    best = -float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.
        for iteration, (image, mask, label, _) in enumerate(train_loader, start=1):
            image = image.to(device, non_blocking=True, memory_format=memory_format)
            target = (label if is_classifier else mask).to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(image)
                loss = criterion(logits.reshape(-1) if is_classifier else logits, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.detach().item() * len(image)
            if iteration % 50 == 0:
                print(f"{name} epoch {epoch}: {iteration}/{len(train_loader)} batches", flush=True)
        score = validation(model, val_loader, device, is_classifier, memory_format)
        row = {"epoch": epoch, "train_loss": running / len(train), "val_score": score}
        history.append(row)
        if score > best:
            best = score
            payload = {"architecture": name, "state": model.state_dict(), "preprocessing_A": signature,
                       "train_split": "A/train", "selected_on": "A/val", "epoch": epoch,
                       "val_score": score, "seed": cfg.SEED}
            temp = ckpt.with_suffix(".tmp")
            torch.save(payload, temp)
            temp.replace(ckpt)
        print(name, row, flush=True)
        pd.DataFrame(history).to_csv(history_path, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=cfg.CACHE)
    parser.add_argument("--run", type=Path, default=cfg.RUN)
    parser.add_argument("--models", nargs="+", choices=[*CLASSIFIERS, *SEGMENTERS],
                        default=list(chain(CLASSIFIERS, SEGMENTERS)))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--channels-first", action="store_true", help="Use contiguous NCHW tensors")
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.lr) <= 0 or len(args.models) != len(set(args.models)):
        parser.error("Positive epochs, batch and learning rate plus distinct models are required")
    if (args.run / "frozen.json").exists():
        raise FileExistsError("This run is frozen; use a new --run")
    (args.run / "models").mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    signature = preprocessing_signature(args.cache / "A")
    train = Slices(args.cache, "A", "train", augment=True)
    val = Slices(args.cache, "A", "val")
    print(json.dumps({"torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
                      "device": str(device), "train": len(train), "val": len(val)}), flush=True)
    settings = {key: value for key, value in vars(args).items() if key not in {"run", "cache"}}
    for name in args.models:
        fit(name, args, device, train, val, signature)
        (args.run / "models" / f"{name}.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
