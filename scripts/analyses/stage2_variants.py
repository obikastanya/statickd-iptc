"""Stage 2 and its variants against Stage 1 alone (Table 4 and the second part of Table S8).

Twelve tables made from finished Stage 1 tables are compared with Stage 1 alone: StaticKD, other selection scores, one
ranking over all scripts, frequency pruning, the 250,000-piece table, and Stage 2 on the table with frozen embeddings.
Seven further comparisons isolate single parts of Stage 2. Holm correction covers the 12 variants and the 7 pairs.
Sets: test macro-F1 and held-out agreement (site clusters), development macro-F1 (articles).

Usage (from the project root): python scripts/analyses/stage2_variants.py
Output: results/analyses/stage2_variants.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import pandas as pd  # noqa: E402

from statickd import comparisons as cmp, evaluation as ev  # noqa: E402

# run -> (selection of pieces, quotas per script, absorption, pieces)
VARIANTS = {
    "statickd": ("StaticKD (expected backoff error)", "yes", "yes", 335_441),
    "stage2_no_absorption": ("expected backoff error", "yes", "no", 335_441),
    "stage2_score_probability_and_row_deviation": ("row deviation and probability", "yes", "no", 335_441),
    "stage2_score_probability": ("probability", "yes", "no", 335_441),
    "stage2_score_row_deviation": ("row deviation", "yes", "no", 335_441),
    "stage2_one_ranking": ("expected backoff error", "no", "yes", 335_441),
    "stage2_one_ranking_no_absorption": ("expected backoff error", "no", "no", 335_441),
    "stage2_one_ranking_score_probability": ("probability", "no", "no", 335_441),
    "frequency_pruning_absorption_335441": ("count in the distillation data", "no", "yes", 335_441),
    "frequency_pruning_335441": ("count in the distillation data", "no", "no", 335_441),
    "stage2_250000": ("expected backoff error, smaller vocabulary", "yes", "yes", 250_000),
    "statickd_frozen_embeddings": ("expected backoff error, frozen embeddings in Stage 1", "yes", "yes", 335_441),
}
PAIRS = {
    "absorption": ("statickd", "stage2_no_absorption"),
    "absorption, one ranking": ("stage2_one_ranking", "stage2_one_ranking_no_absorption"),
    "absorption, frequency pruning": ("frequency_pruning_absorption_335441", "frequency_pruning_335441"),
    "absorption, frozen embeddings": ("statickd_frozen_embeddings", "statickd_frozen_embeddings_no_absorption"),
    "quotas per script": ("stage2_no_absorption", "stage2_one_ranking_no_absorption"),
    "expected backoff error - row deviation and probability":
        ("stage2_no_absorption", "stage2_score_probability_and_row_deviation"),
    "expected backoff error - probability": ("stage2_no_absorption", "stage2_score_probability"),
}


def run() -> dict:
    out = {"stage1": {}, "variants": {v: {} for v in VARIANTS}, "pairs": {}}
    for s in ("test", "dev", "heldout"):
        runs = [cmp.STAGE1, *VARIANTS, *({a for p in PAIRS.values() for a in p} - set(VARIANTS) if s == "test" else ())]
        full, values = cmp.resampled_runs(runs, s)
        out["stage1"][s] = full[cmp.STAGE1]
        rows = cmp.add_holm({v: cmp.compare(values[v] - values[cmp.STAGE1], full[v] - full[cmp.STAGE1]) for v in VARIANTS})
        for v, r in rows.items():
            out["variants"][v][s] = {"score": full[v], **r}
        if s == "test":
            out["pairs"] = cmp.add_holm({k: cmp.compare(values[a] - values[b], full[a] - full[b], cmp.N_CI)
                                         for k, (a, b) in PAIRS.items()})
    out["stage1"]["indian_accuracy"] = cmp.indian_accuracy(cmp.STAGE1)
    for v in VARIANTS:
        out["variants"][v]["indian_accuracy"] = cmp.indian_accuracy(v)
        out["variants"][v]["same_test_topic_as_stage1"] = cmp.accuracy(ev.pred_view(v, "test"),
                                                                       ev.pred_view(cmp.STAGE1, "test"))
    return out


def tables(res: dict) -> dict[str, pd.DataFrame]:
    s1 = res["stage1"]
    rows = [{"selection": "Stage 1 alone (all pieces)", "per script": "", "absorption": "", "pieces": 500_353,
             "test macro-F1": round(s1["test"], 3), "Indian languages": round(s1["indian_accuracy"], 3)}]
    for v, (name, script, absorption, pieces) in VARIANTS.items():
        r = res["variants"][v]
        rows.append({"selection": name, "per script": script, "absorption": absorption, "pieces": pieces,
                     "test macro-F1": round(r["test"]["score"], 3),
                     "difference to Stage 1": cmp.text(r["test"]) + cmp.stars(r["test"]),
                     "p (Holm)": round(r["test"]["p_holm"], 3), "TOST p (Holm)": round(r["test"]["tost_p_holm"], 3),
                     "dev": f"{r['dev']['delta']:+.3f}{cmp.stars(r['dev'])}",
                     "held-out": f"{r['heldout']['delta']:+.3f}{cmp.stars(r['heldout'])}",
                     "Indian languages": round(r["indian_accuracy"], 3)})
    pairs = [{"comparison": k, "difference": cmp.text(r), "p (Holm)": round(r["p_holm"], 3), "TOST p": round(r["tost_p"], 4)}
             for k, r in res["pairs"].items()]
    return {"variants": pd.DataFrame(rows).set_index("selection").fillna(""),
            "pairs": pd.DataFrame(pairs).set_index("comparison")}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    result = run()
    cmp.publish("stage2_variants", result, tables(result))
