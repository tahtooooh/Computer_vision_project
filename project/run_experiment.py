"""Run the complete protocol, reusing only completed stages in the selected run."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import config as cfg


def execute(*arguments):
    print(">>>", *arguments, flush=True)
    subprocess.run([sys.executable, *map(str, arguments)], cwd=cfg.ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=cfg.CACHE)
    parser.add_argument("--run", type=Path, default=cfg.RUN)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device")
    parser.add_argument("--channels-first", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--raw-a", type=Path, default=cfg.RAW_A)
    parser.add_argument("--raw-b", type=Path, default=cfg.RAW_B)
    args = parser.parse_args()
    cache, run = args.cache.resolve(), args.run.resolve()
    common = ["--cache", cache, "--run", run, "--batch", args.batch]
    if args.device:
        common.extend(["--device", args.device])
    layout_flag = ["--channels-first"] if args.channels_first else []
    amp_flag = ["--no-amp"] if args.no_amp else []
    if not (cache / "A").exists():
        execute("-m", "data.preprocess_nifti", "--dataset", "A", "--raw", args.raw_a.resolve(),
                "--cache", cache)
    if not (run / "frozen.json").exists():
        for name in ("resnet18", "densenet121", "unet", "attention_unet"):
            completed = run / "models" / f"{name}.json"
            if completed.is_file():
                epochs = json.loads(completed.read_text(encoding="utf-8"))["epochs"]
                if epochs != args.epochs:
                    raise ValueError(f"{name} completed {epochs} epochs in {run}, expected {args.epochs}")
            else:
                execute("training.py", *common, *layout_flag, *amp_flag, "--epochs", args.epochs,
                        "--models", name)
        execute("calibrate.py", *common, *layout_flag)
    if not (run / "test_A").exists():
        execute("evaluate.py", *common, "--dataset", "A")
    if not (cache / "B").exists():
        execute("-m", "data.preprocess_nifti", "--dataset", "B", "--raw", args.raw_b.resolve(),
                "--cache", cache)
    if not (run / "external_B").exists():
        execute("evaluate.py", *common, "--dataset", "B")


if __name__ == "__main__":
    main()
