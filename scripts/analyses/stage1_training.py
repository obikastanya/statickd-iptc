"""Contribution of the training components of Stage 1 (Tables 8 and S7, last part of Table S8).

Ten variants change one component of the training (five seeds each) and four add an optional component (three seeds each).
All seeds of both variants are scored on the same resamples, and their mean scores are compared with Stage 1 as proposed
(ten seeds). Holm correction covers the 14 comparisons. The control trained on 20,000 CC-News articles is compared
separately.

Usage (from the project root): python scripts/analyses/stage1_training.py
Output: results/analyses/stage1_training.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from statickd import analysis as an  # noqa: E402
from statickd import comparisons as cmp  # noqa: E402
from statickd import evaluation as ev  # noqa: E402
from statickd.data import load_distillation_pool  # noqa: E402
from statickd.experiments import ABLATIONS, ABLATION_SEEDS, run_name  # noqa: E402

NAMES = {"full": "Stage 1 as proposed", "random_init": "Randomly initialized embeddings", "frozen": "Frozen embeddings",
         "emm_only": "EMMediaTopic only (20,000 articles, 4 languages)", "data130k": "130,000 distillation articles",
         "hard": "Hard teacher labels", "tau0.5": "tau = 0.5", "tau2": "tau = 2", "tau4": "tau = 4", "no_tdrop": "No token dropout",
         "mlp": "Hidden layer with 512 units (cannot be folded)", "bigram": "+ hashed bigrams",
         "idf": "+ average weighted by the square root of the inverse document frequency",
         "conf": "+ article weight equal to the teacher confidence", "gpt_ce": "+ cross-entropy loss on the GPT-4o labels"}
CONTROL = "ccnews20k"
CONTROL_NAME = "CC-News only (20,000 articles, 69 languages)"
BY_COVERAGE = ["full", "random_init", "frozen", "emm_only", CONTROL, "hard", "tau2", "mlp"]     # rows of Table S7
MARGINS = (0.005, 0.01, 0.02)


def runs_of(code: str) -> list[str]:
    return [run_name(code, s) for s in (ABLATION_SEEDS if code == CONTROL else ABLATIONS[code][2])]


def run() -> dict:
    codes = [*NAMES, CONTROL]
    out = {"scores": {c: {"seeds": len(runs_of(c))} for c in codes}, "tests": {}, "control": {}}
    for s in ("dev", "heldout", "test"):
        full, values = cmp.resampled_runs([r for c in codes for r in runs_of(c)], s)
        mean = {c: float(np.mean([full[r] for r in runs_of(c)])) for c in codes}
        boot = {c: np.mean([values[r] for r in runs_of(c)], axis=0) for c in codes}
        for c in codes:
            out["scores"][c][s] = {"mean": mean[c], "sd": float(np.std([full[r] for r in runs_of(c)], ddof=1))}
        out["tests"][s] = cmp.add_holm({c: cmp.compare(boot[c] - boot["full"], mean[c] - mean["full"])
                                        for c in NAMES if c != "full"})
        out["control"][s] = {ref: cmp.compare(boot[CONTROL] - boot[ref], mean[CONTROL] - mean[ref]) for ref in ("full", "emm_only")}
    for r in out["tests"]["test"].values():
        r["within"] = {str(d): bool(-d < r["ci90"][0] and r["ci90"][1] < d) for d in MARGINS}
    test = ev.eval_set("test")
    tier = test["lang"].map(an.language_info(test, load_distillation_pool()["lang"].value_counts())["distil_tier"]).to_numpy()
    y = test["y"].to_numpy()
    out["by_coverage"] = {c: {t: float(np.mean([ev.macro_f1(y[tier == t], ev.load_pred(r, "test")[tier == t]) for r in runs_of(c)]))
                              for t in an.GROUP_ORDER["distil_tier"]} for c in BY_COVERAGE}
    return out


def tables(res: dict) -> dict[str, pd.DataFrame]:
    names = {**NAMES, CONTROL: CONTROL_NAME}
    rows, optional, margins = [], [], []
    for c, sc in res["scores"].items():
        if c in ("bigram", "idf", "conf", "gpt_ce"):
            continue
        row = {"variant": names[c], "seeds": sc["seeds"]}
        for s in ("dev", "heldout", "test"):
            t = res["tests"][s].get(c)
            row[s] = f"{sc[s]['mean']:.3f} ± {sc[s]['sd']:.3f}" + (cmp.stars(t) if t else "")
        t = res["tests"]["test"].get(c) or (res["control"]["test"]["full"] if c == CONTROL else None)
        row["difference on test"] = "" if t is None else cmp.text(t) + (" equivalent" if t.get("tost_p_holm", 1) < 0.05 else "")
        rows.append(row)
    for c, t in res["tests"]["test"].items():
        ci90 = f"[{t['ci90'][0]:+.3f}, {t['ci90'][1]:+.3f}]"
        if c in ("bigram", "idf", "conf", "gpt_ce"):
            optional.append({"component": names[c], "difference": cmp.text(t), "p (Holm)": t["p_holm"], "90% interval": ci90, "TOST p": t["tost_p"]})
        margins.append({"variant": names[c], "difference": t["delta"], "90% interval": ci90,
                        **{f"within {d}": t["within"][str(d)] for d in MARGINS}, "p (Holm)": t["p_holm"], "TOST p": t["tost_p"],
                        "TOST p (Holm)": t["tost_p_holm"]})
    cover = pd.DataFrame([{"variant": names[c], "dev": res["scores"][c]["dev"]["mean"], **r} for c, r in res["by_coverage"].items()])
    return {"components": pd.DataFrame(rows).set_index("variant"), "by_coverage": cover.set_index("variant").round(3),
            "optional": pd.DataFrame(optional).set_index("component").round(3), "margins": pd.DataFrame(margins).set_index("variant").round(3)}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    result = run()
    cmp.publish("stage1_training", result, tables(result))
