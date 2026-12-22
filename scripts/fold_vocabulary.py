"""Stage 2 of StaticKD: fold the vocabulary of a Stage 1 table. Runs on the CPU in about a minute and reads no text.

Without arguments, the script reads the Stage 1 table of the data record (models/stage1) and writes the final model
StaticKD with 335,441 pieces to models/final/statickd.

Usage (from the project root):
    python scripts/fold_vocabulary.py                               # StaticKD
    python scripts/fold_vocabulary.py --pieces 250000 --out models/variants/stage2_250000
    python scripts/fold_vocabulary.py --compare data/zenodo/models/statickd    # also check against a saved model
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from statickd import vocab_folding as vf  # noqa: E402
from statickd.paths import LOCAL_FINAL_MODELS_DIR, STAGE1_MODEL  # noqa: E402


def compare(a: Path, b: Path) -> bool:
    """True if two saved models have the same table, bias, and tokenizer."""
    x, y = np.load(a / "model.npz"), np.load(b / "model.npz")
    same = {k: k in y and np.array_equal(x[k], y[k]) for k in x.files}
    same["tokenizer"] = (a / "tokenizer.json").read_text("utf8") == (b / "tokenizer.json").read_text("utf8")
    print(f"identical to {b}: " + ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in same.items()))
    return all(same.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage1", type=Path, default=STAGE1_MODEL, help="folder of the Stage 1 model")
    parser.add_argument("--out", type=Path, default=LOCAL_FINAL_MODELS_DIR / "statickd")
    parser.add_argument("--pieces", type=int, default=vf.N_PIECES, help="number of kept token pieces")
    parser.add_argument("--score", choices=vf.SCORES, default="expected_backoff_error")
    parser.add_argument("--one-ranking", action="store_true", help="rank all writing scripts together")
    parser.add_argument("--no-absorption", action="store_true")
    parser.add_argument("--compare", type=Path, help="saved model that the result is compared with")
    args = parser.parse_args()
    t0 = time.perf_counter()
    out = vf.fold_vocabulary(args.stage1, args.out, args.pieces, score=args.score, per_script=not args.one_ranking,
                             absorption=not args.no_absorption)
    print(f"{args.stage1} -> {out}: {args.pieces:,} pieces in {time.perf_counter() - t0:.0f} s")
    if args.compare and not compare(out, args.compare):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
