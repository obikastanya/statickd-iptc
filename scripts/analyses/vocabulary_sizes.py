"""Stage 2 against frequency pruning at seven vocabulary sizes and by language coverage (Fig. 3, Tables 5 and S5).

Stage 2 and both versions of frequency pruning reduce the same Stage 1 table to 150,000 to 450,000 pieces. The script
compares them on the test set, on the development and held-out sets, and within the three groups of test languages with
at least 500, 1 to 499, and no distillation articles. Holm correction covers the seven sizes within each comparison.
The memory comes from one measurement per table in results/measurements/size_curve_memory.jsonl.

Usage (from the project root): python scripts/analyses/vocabulary_sizes.py
Output: results/analyses/vocabulary_sizes.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import pandas as pd  # noqa: E402

from statickd import analysis as an, comparisons as cmp, evaluation as ev  # noqa: E402
from statickd.data import load_distillation_pool  # noqa: E402
from statickd.paths import SIZE_CURVE_MEMORY  # noqa: E402

SIZES = (450_000, 400_000, 335_441, 300_000, 250_000, 200_000, 150_000)
METHODS = {"stage2": "Stage 2", "frequency_pruning_absorption": "frequency pruning with absorption",
           "frequency_pruning": "frequency pruning"}
REFERENCES = (("stage2", "frequency_pruning_absorption"), ("stage2", "frequency_pruning"), ("stage2", "stage1"),
              ("frequency_pruning", "stage1"))


def run_name(method: str, size: int) -> str:
    return "statickd" if (method, size) == ("stage2", 335_441) else f"{method}_{size}"


def memory() -> dict[str, float]:
    rows = [json.loads(x) for x in SIZE_CURVE_MEMORY.read_text(encoding="utf8").splitlines() if x.strip()]
    return {r["model"]: r["rss_model_mb"] for r in rows}


def compare_sizes(view: pd.DataFrame, set_name: str) -> dict:
    y, idx = view["y"].to_numpy(), view.index.to_numpy()
    runs = [cmp.STAGE1, *(run_name(m, s) for m in METHODS for s in SIZES)]
    predictions = {r: ev.load_pred(r, set_name)[idx] for r in runs}
    clusters = None if set_name == "dev" else view["cluster"].to_numpy()
    full, values = cmp.resampled(predictions, y, clusters, cmp.METRIC[set_name])
    out = {"articles": len(y), "score": full, "tests": {}}
    for a, b in REFERENCES:
        rows = {}
        for s in SIZES:
            x, r = run_name(a, s), cmp.STAGE1 if b == "stage1" else run_name(b, s)
            rows[s] = cmp.compare(values[x] - values[r], full[x] - full[r])
        out["tests"][f"{a} - {b}"] = cmp.add_holm(rows)
    return out


def run() -> dict:
    test = ev.eval_view("test")
    info = an.language_info(test, load_distillation_pool()["lang"].value_counts())
    test = test.join(info[["distil_tier"]], on="lang")
    out = {s: compare_sizes(ev.eval_view(s), s) for s in ("test", "dev", "heldout")}
    out["coverage"] = {tier: {"languages": int(g["lang"].nunique()), **compare_sizes(g, "test")}
                       for tier, g in test.groupby("distil_tier")}
    ram = memory()
    out["points"] = {r: {"indian_accuracy": cmp.indian_accuracy(r), "memory_mib": ram[r]}
                     for r in [cmp.STAGE1, *(run_name(m, s) for m in METHODS for s in SIZES)]}
    return out


def tables(res: dict) -> dict[str, pd.DataFrame]:
    rows = []
    for method, name in {"stage1": "Stage 1 alone", **METHODS}.items():
        for s in (SIZES if method != "stage1" else (500_353,)):
            r = run_name(method, s) if method != "stage1" else cmp.STAGE1
            row = {"method": name, "pieces": s, "test": res["test"]["score"][r], "dev": res["dev"]["score"][r],
                   "held-out": res["heldout"]["score"][r], "Indian languages": res["points"][r]["indian_accuracy"],
                   "memory (MiB)": round(res["points"][r]["memory_mib"])}
            if method.startswith("frequency"):
                t = _at(res["test"]["tests"][f"stage2 - {method}"], s)
                row.update({"Stage 2 - method": cmp.text(t), "p (Holm)": round(t["p_holm"], 3)})
            rows.append(row)
    coverage = []
    for tier in an.GROUP_ORDER["distil_tier"]:
        c = res["coverage"][tier]
        row = {"distillation articles": tier, "languages": c["languages"], "articles": c["articles"],
               "Stage 1": c["score"]["stage1"], "StaticKD": c["score"]["statickd"]}
        for m in ("frequency_pruning_absorption", "frequency_pruning"):
            t = _at(c["tests"][f"stage2 - {m}"], 335_441)
            row.update({METHODS[m]: c["score"][f"{m}_335441"], f"StaticKD - {METHODS[m]}": cmp.text(t),
                        f"p (Holm), {METHODS[m]}": round(t["p_holm"], 3)})
        coverage.append(row)
    versus = [{"pieces": s, **{k: _at(res["test"]["tests"]["stage2 - stage1"], s)[k] for k in ("delta", "tost_p", "tost_p_holm")}}
              for s in SIZES]
    return {"sizes": pd.DataFrame(rows).set_index(["method", "pieces"]).round(3).fillna(""),
            "stage2_against_stage1": pd.DataFrame(versus).set_index("pieces").round(4),
            "coverage": pd.DataFrame(coverage).set_index("distillation articles").round(3).T}


def _at(rows: dict, size: int) -> dict:
    return rows.get(size) or rows[str(size)]     # JSON turns the sizes into text


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    result = run()
    cmp.publish("vocabulary_sizes", result, tables(result))
