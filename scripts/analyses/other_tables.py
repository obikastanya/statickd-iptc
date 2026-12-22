"""Stage 2 and frequency pruning on ten other token-logit tables (Tables 6 and S6).

Nine tables come from the training variants of Stage 1 and one from the folded linear Model2Vec classifier. Each is the
mean of three seeds and is reduced to 335,441 pieces with every method. Holm correction covers the ten tables within each
comparison. The tables themselves are built by scripts/build_stage2_variants.py; this script reads their predictions.

Usage (from the project root): python scripts/analyses/other_tables.py
Output: results/analyses/other_tables.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import pandas as pd  # noqa: E402

from statickd import comparisons as cmp  # noqa: E402

TABLES = {"hard_labels": "Hard teacher labels", "emmediatopic_only": "EMMediaTopic only (4 languages)",
          "130k_documents": "130,000 distillation articles", "random_init_embeddings": "Randomly initialized embeddings",
          "frozen_embeddings": "Frozen embeddings", "no_token_dropout": "No token dropout", "tau_0_5": "tau = 0.5",
          "tau_2": "tau = 2", "tau_4": "tau = 4", "model2vec_linear": "Model2Vec linear classifier"}
METHODS = {"all_pieces": "all pieces", "stage2": "Stage 2", "frequency_pruning_absorption": "frequency pruning with absorption",
           "frequency_pruning": "frequency pruning"}


def run() -> dict:
    runs = {(t, m): f"other_table_{t}_{m}" for t in TABLES for m in METHODS}
    full, values = cmp.resampled_runs(runs.values())
    out = {"tables": {t: {m: {"test": full[runs[t, m]], "dev": cmp.score(runs[t, m], "dev"),
                              "heldout": cmp.score(runs[t, m], "heldout"), "indian_accuracy": cmp.indian_accuracy(runs[t, m])}
                          for m in METHODS} for t in TABLES}, "tests": {}}
    for m in ("all_pieces", "frequency_pruning_absorption", "frequency_pruning"):
        out["tests"][f"stage2 - {m}"] = cmp.add_holm(
            {t: cmp.compare(values[runs[t, "stage2"]] - values[runs[t, m]], full[runs[t, "stage2"]] - full[runs[t, m]])
             for t in TABLES})
    return out


def tables(res: dict) -> dict[str, pd.DataFrame]:
    rows = []
    for t, name in TABLES.items():
        r, d = res["tables"][t], {m: res["tests"][f"stage2 - {m}"][t] for m in METHODS if m != "stage2"}
        same = d["all_pieces"]
        rows.append({"table": name, **{label: r[m]["test"] for m, label in METHODS.items()},
                     "Stage 2 - all pieces": cmp.text(same) + (" equivalent" if same["equivalent"] and same["tost_p_holm"] < 0.05 else ""),
                     "- with absorption": f"{d['frequency_pruning_absorption']['delta']:+.3f}{cmp.stars(d['frequency_pruning_absorption'])}",
                     "- without": f"{d['frequency_pruning']['delta']:+.3f}{cmp.stars(d['frequency_pruning'])}",
                     **{f"Indian: {label}": r[m]["indian_accuracy"] for m, label in METHODS.items()},
                     "dev change": r["stage2"]["dev"] - r["all_pieces"]["dev"]})
    return {"other_tables": pd.DataFrame(rows).set_index("table").round(3)}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    result = run()
    cmp.publish("other_tables", result, tables(result))
