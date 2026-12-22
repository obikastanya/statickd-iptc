"""Dependence on the training seeds: all 120 ensembles of three of the ten Stage 1 seeds.

The record holds the test predictions of every ensemble before and after Stage 2. Each draw of the bootstrap picks one
ensemble at random and resamples whole sites, so the intervals cover the articles and the seeds. StaticKD is compared with
the 16 models of Table 7, and Stage 2 with Stage 1 of the same ensemble. The ensembles are built by
scripts/build_stage2_variants.py --groups seed_ensembles, which needs the ten trained students.

Usage (from the project root): python scripts/analyses/seed_ensembles.py
Output: results/analyses/seed_ensembles.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from statickd import comparisons as cmp  # noqa: E402
from statickd import evaluation as ev  # noqa: E402
from statickd.paths import LOCAL_SEED_ENSEMBLES_DIR, SEED_ENSEMBLES_DIR, released_or_local  # noqa: E402


def predictions(stage: str) -> dict[str, np.ndarray]:
    df = pd.read_parquet(released_or_local(LOCAL_SEED_ENSEMBLES_DIR, SEED_ENSEMBLES_DIR) / f"{stage}.parquet")
    df = df.set_index(df["doc_id"].astype(str)).loc[ev.eval_view("test")["doc_id"].astype(str)]
    return {c: df[c].to_numpy() for c in df.columns if c.startswith("seeds_")}


def run() -> dict:
    y, clusters = cmp.reference("test")
    one, two = predictions("stage1"), predictions("stage2")
    names = list(two)
    pred = {**{("stage1", n): one[n] for n in names}, **{("stage2", n): two[n] for n in names},
            **{m: ev.pred_view(m, "test") for m in cmp.BASELINES}}
    full, values = cmp.resampled(pred, y, clusters)
    pick = np.random.default_rng(2).integers(0, len(names), cmp.B)
    drawn = {s: np.array([values[s, names[j]][b] for b, j in enumerate(pick)]) for s in ("stage1", "stage2")}
    scores = {s: [full[s, n] for n in names] for s in ("stage1", "stage2")}
    change = np.subtract(scores["stage2"], scores["stage1"])
    spread = lambda v: {"min": float(np.min(v)), "mean": float(np.mean(v)), "max": float(np.max(v))}  # noqa: E731
    return {"n_ensembles": len(names), "stage1": spread(scores["stage1"]), "stage2": spread(scores["stage2"]),
            "stage2 - stage1": {**cmp.compare(drawn["stage2"] - drawn["stage1"], change.mean()), "range": spread(change)},
            "statickd - model": cmp.add_holm({m: cmp.compare(drawn["stage2"] - values[m], spread(scores["stage2"])["mean"] - full[m])
                                              for m in cmp.BASELINES}, tests=("p",))}


def tables(res: dict) -> dict[str, pd.DataFrame]:
    s = res["stage2 - stage1"]
    spread = pd.DataFrame({"Stage 1": res["stage1"], "StaticKD": res["stage2"], "StaticKD - Stage 1": s["range"]}).T
    rows = [{"comparison": "Stage 1 of the same ensemble", "difference": cmp.text(s), "TOST p": s["tost_p"]}]
    rows += [{"comparison": cmp.NAMES[m], "difference": cmp.text(r) + cmp.stars(r), "p (Holm)": r["p_holm"], "TOST p": r["tost_p"]}
             for m, r in res["statickd - model"].items()]
    return {"scores": spread.round(4), "tests": pd.DataFrame(rows).set_index("comparison").round(4)}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    result = run()
    cmp.publish("seed_ensembles", result, tables(result))
