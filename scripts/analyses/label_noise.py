"""Accuracy of seven models on editorial labels and on checked labels of the same articles (Table S4).

The checked labels come from the article-level audit (300 articles) and from the blind double annotation (100 articles).
Intervals of single accuracies are Wilson intervals. Differences between models use a paired bootstrap over articles
with 2,000 resamples.

Usage (from the project root): python scripts/analyses/label_noise.py
Output: results/analyses/label_noise.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from statickd import comparisons as cmp  # noqa: E402
from statickd import evaluation as ev  # noqa: E402

MODELS = [cmp.TEACHER, "minilm_l6_kd", "distilmbert_kd", "model2vec_classifier_kd", "tfidf_svm_kd", "fasttext_kd_subword", cmp.STATICKD]
COMPARED = [cmp.TEACHER, "minilm_l6_kd", "model2vec_classifier_kd"]
SAMPLES = {"article-level audit": ("audit_editorial", "audit_checked"),
           "blind double annotation": ("double_annotation_editorial", "double_annotation_human")}


def wilson(correct: int, n: int) -> list[float]:
    ci = stats.binomtest(int(correct), int(n)).proportion_ci(method="wilson")
    return [float(ci.low), float(ci.high)]


def run() -> dict:
    sets, out = cmp.checked_label_sets(), {}
    for sample, (editorial, checked) in SAMPLES.items():
        rows = sets[editorial][0]
        n = np.arange(len(rows))
        pred = {m: ev.load_pred(m, "test")[rows] for m in MODELS}
        hit = {k: {m: sets[name][1][n, p].astype(float) for m, p in pred.items()}
               for k, name in (("editorial", editorial), ("checked", checked))}
        rng = np.random.default_rng(0)
        draws = [rng.integers(0, len(rows), len(rows)) for _ in range(cmp.B)]
        boot = {k: {m: np.array([h[i].mean() for i in draws]) for m, h in v.items()} for k, v in hit.items()}
        block = {"n": len(rows), "accuracy": {m: {k: {"value": float(hit[k][m].mean()), "ci95": wilson(hit[k][m].sum(), len(rows))}
                                                  for k in hit} for m in MODELS}, "statickd - model": {}}
        for m in COMPARED:
            d = {k: boot[k][cmp.STATICKD] - boot[k][m] for k in hit}
            v = {k: float(hit[k][cmp.STATICKD].mean() - hit[k][m].mean()) for k in hit}
            block["statickd - model"][m] = {
                **{k: {"delta": v[k], "ci95": cmp.interval(d[k][:cmp.N_CI]), "p": cmp.p_two_sided(d[k])} for k in hit},
                "change": {"delta": v["checked"] - v["editorial"], "ci95": cmp.interval(d["checked"] - d["editorial"]),
                           "p": cmp.p_two_sided(d["checked"] - d["editorial"])}}
        gains = [block["accuracy"][m]["checked"]["value"] - block["accuracy"][m]["editorial"]["value"] for m in MODELS]
        block["gain_range"] = [min(gains), max(gains)]
        out[sample] = block
    return out


def tables(res: dict) -> dict[str, pd.DataFrame]:
    acc = {}
    for sample, block in res.items():
        for m in MODELS:
            for k, r in block["accuracy"][m].items():
                acc.setdefault(cmp.NAMES[m], {})[f"{sample}, {k}"] =                     f"{100 * r['value']:.1f} [{100 * r['ci95'][0]:.1f}, {100 * r['ci95'][1]:.1f}]"
    delta = pd.DataFrame([{"sample": s, "StaticKD minus": cmp.NAMES[m], "labels": k, "difference": cmp.text(r), "p": r["p"]}
                          for s, block in res.items() for m, d in block["statickd - model"].items() for k, r in d.items()])
    return {"accuracy": pd.DataFrame(acc).T, "differences": delta.set_index(["sample", "StaticKD minus", "labels"]).round(3)}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    result = run()
    cmp.publish("label_noise", result, tables(result))
