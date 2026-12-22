"""What Stage 2 does to the Stage 1 table, computed while the model is built (Sections 3.4 and 6.2).

Counts of kept, removed, and updated pieces, the share kept per script, the backoff error of the removed pieces and of the
two example pieces, the agreement of the predicted backoff segmentation with the tokenizer on 3,000 removed whole words,
the size of the files, and the time of the whole computation on the CPU. The result is compared with the released model.

Usage (from the project root): python scripts/analyses/stage2_details.py
Output: results/analyses/stage2_details.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from statickd import comparisons as cmp  # noqa: E402
from statickd import vocab_folding as vf  # noqa: E402
from statickd.paths import STAGE1_MODEL, STATICKD_MODEL  # noqa: E402

EXAMPLES = ("▁received", "▁weather")
N_WORDS = 3000


def run() -> dict:
    start = time.perf_counter()
    stage1 = vf.Stage1Table(STAGE1_MODEL)
    vocab = stage1.vocab
    score = vf.selection_score("expected_backoff_error", stage1.table, vocab, stage1.segmentations)
    keep = vf.select(vocab, score, vf.N_PIECES, True, stage1.always_keep)
    table, updated = vf.absorb(stage1.table, vocab, keep)
    seconds = time.perf_counter() - start

    error = vf.backoff_errors(stage1.table, vocab, stage1.segmentations)
    removed, position = np.flatnonzero(~keep), {p: i for i, p in enumerate(vocab.pieces)}
    out = {"pieces": len(vocab.pieces), "pieces_with_several_characters": len(vocab.multi), "kept": int(keep.sum()), "removed": len(removed),
           "updated_rows": updated, "single_characters_and_special_tokens_kept": bool(keep[vocab.single].all()),
           "share_kept_of_pieces_with_several_characters": float(keep[vocab.multi].mean()), "seconds": seconds,
           "median_error_of_removed_pieces": float(np.nanmedian(error[removed])), "examples": {}, "scripts": {}}
    for piece in EXAMPLES:
        i = position[piece]
        parts = stage1.segmentations[int(np.searchsorted(vocab.multi, i))]
        out["examples"][piece] = {"kept": bool(keep[i]), "error": float(error[i]), "backoff": [vocab.pieces[k] for k in parts]}
    for s in sorted(set(vocab.script[vocab.multi])):
        m = vocab.multi[vocab.script[vocab.multi] == s]
        out["scripts"][s] = {"pieces": len(m), "kept": int(keep[m].sum()), "share": float(keep[m].mean())}

    # the tokenizer of the reduced vocabulary splits a removed word into the predicted pieces
    tokenizer, old = Tokenizer.from_file(str(STATICKD_MODEL / "tokenizer.json")), np.flatnonzero(keep)
    words = [i for i in removed if vocab.pieces[i].startswith("▁") and vocab.pieces[i][1:].isalpha()]
    words = np.random.default_rng(0).choice(words, N_WORDS, replace=False)
    predicted = vf.backoff_segmentations(vocab, words, allowed=keep)
    actual = [[int(old[k]) for k in tokenizer.encode(vocab.pieces[i][1:], add_special_tokens=False).ids] for i in words]
    out["segmentation_check"] = {"words": N_WORDS, "correct": sum(a == b for a, b in zip(actual, predicted))}

    released = np.load(STATICKD_MODEL / "model.npz")["token_table"]
    out["equal_to_released_table"] = bool(np.array_equal(table[keep].astype(np.float16), released))
    size = lambda folder: sum(f.stat().st_size for f in Path(folder).iterdir()) / 2**20  # noqa: E731
    out["mebibytes"] = {"Stage 1, file": size(STAGE1_MODEL), "Stage 1, table": stage1.table.shape[0] * stage1.table.shape[1] * 2 / 2**20,
                        "StaticKD, file": size(STATICKD_MODEL), "StaticKD, table": released.nbytes / 2**20}
    return out


def tables(res: dict) -> dict[str, pd.DataFrame]:
    counts = {k: v for k, v in res.items() if not isinstance(v, dict)}
    return {"counts": pd.DataFrame({"value": counts}), "scripts": pd.DataFrame(res["scripts"]).T.sort_values("pieces", ascending=False).round(3)}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    result = run()
    cmp.publish("stage2_details", result, tables(result))
    for key in ("examples", "segmentation_check", "mebibytes"):
        print(key, result[key])
