"""Sparse-Distillation-style baseline: final runs of the configuration selected on dev, seeds 0, 1, 2.

The configuration of each size comes from ANALYSES_DIR/sdstyle/tuning.json (sdstyle_tune.py --select), or from the
shipped MEASUREMENTS_DIR/sdstyle_tuning.json when the selection was not run again. Each model
is saved in SDSTYLE_MODELS_DIR/sdstyle_<size>_s<seed>/ (fp16 embeddings) and evaluated with
the NumPy predictor through statickd.evaluation.evaluate_model, so its logits are stored as
PREDICTIONS/sdstyle_<size>_s<seed>__{dev,heldout,test}.npz. The reported model of
each size is seed 0.

Trains models, so it is not part of the reproduction from the released data record (the record has the
predictions of all six runs).

Usage (from the project root):
    python scripts/analyses/sdstyle_train_final.py --size small --seeds 0 1 2
Output: SDSTYLE_MODELS_DIR/sdstyle_<size>_s<seed>/ and PREDICTIONS/sdstyle_<size>_s<seed>__<set>.npz.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from statickd.evaluation import EVAL_SETS, evaluate_model, has_predictions  # noqa: E402
from statickd.paths import ANALYSES_DIR, MEASUREMENTS_DIR, released_or_local  # noqa: E402
from statickd.sdstyle import SD_DIR, SDConfig, SDStyleModel, train  # noqa: E402

TUNING = released_or_local(ANALYSES_DIR / "sdstyle" / "tuning.json", MEASUREMENTS_DIR / "sdstyle_tuning.json")
SIZES = {"small": {"dim": 128, "buckets": 524_288}, "large": {"dim": 128, "buckets": 1_600_000}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=list(SIZES), required=True)
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    sel = json.loads(TUNING.read_text(encoding="utf8"))["selected"][args.size]
    for seed in args.seeds:
        name = f"sdstyle_{args.size}_s{seed}"
        out = SD_DIR / name
        t0 = time.perf_counter()
        if not (out / "embeddings.npy").exists():
            cfg = SDConfig(name=name, seed=seed, hidden=sel["hidden"], lr_emb=sel["lr_emb"], epochs=sel["max_epochs"],
                           **SIZES[args.size])
            train(cfg, out_dir=out)
        if not all(has_predictions(name, s) for s in EVAL_SETS):
            summary = evaluate_model(name, SDStyleModel(out))
        else:
            summary = evaluate_model(name, None)
        line = " ".join(f"{s}={summary[s]['macro_f1']:.4f}/{summary[s]['accuracy']:.4f}" for s in EVAL_SETS)
        print(f"{name}: {line} ({time.perf_counter() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
