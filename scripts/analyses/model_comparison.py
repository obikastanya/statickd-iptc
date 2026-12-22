"""Accuracy of all models and the paired tests against StaticKD (Table 7, first part of Table S8).

* Scores of every model on the development, held-out, and test set with 95% intervals and the share of the teacher score.
* Paired site-cluster bootstrap of StaticKD against 16 models with Holm correction, and TOST for 17 comparisons (the 16
  models and the cascade against the 8-bit teacher).
* The same 16 tests with the source-stratified bootstrap, with the mean macro-F1 of the six sources, and with 20,000
  resamples (seed 1).
* StaticKD with 512 instead of 1,024 tokens, and Wilcoxon signed-rank tests over the 47 languages.

Usage (from the project root): python scripts/analyses/model_comparison.py
Output: results/analyses/model_comparison.json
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

MODELS = [*cmp.BASELINES, cmp.STATICKD, cmp.STAGE1]
CASCADE, SHORT_INPUT = "cascade_theta_0_9", "statickd_512_tokens"
MARGINS = (0.005, 0.01, 0.02)


def scores() -> dict:
    out = {}
    for s in ("dev", "heldout", "test"):
        view = ev.eval_view(s)
        y, clusters = cmp.reference(s)
        runs = [m for m in MODELS if not (s == "heldout" and m in (cmp.TEACHER, cmp.TEACHER_8BIT))]
        pred = {m: ev.pred_view(m, s) for m in runs}
        full, values = cmp.resampled(pred, y, clusters, cmp.METRIC[s], cmp.N_CI)
        for m in runs:
            r = out.setdefault(m, {})
            r[s] = {"score": full[m], "ci95": cmp.interval(values[m]), "accuracy": cmp.accuracy(y, pred[m])}
            if s != "heldout":
                r[s]["share_of_teacher"] = full[m] / full[cmp.TEACHER]
                r[s]["share_of_teacher_ci95"] = cmp.interval(values[m] / values[cmp.TEACHER])
            if s == "test":
                r[s]["mean_per_source"] = ev.grouped_macro_f1(y, pred[m], view["source"])
                r[s]["macro_f1_per_language"] = ev.grouped_macro_f1(y, pred[m], view["lang"])
    return out


def family(values: dict, full: dict, n_ci: int = cmp.N_CI) -> dict:
    """StaticKD minus each of the 16 models."""
    return cmp.add_holm({m: cmp.compare(values[cmp.STATICKD] - values[m], full[cmp.STATICKD] - full[m], n_ci)
                         for m in cmp.BASELINES}, tests=("p",))


def margins(row: dict) -> dict:
    lo, hi = row["ci90"]
    return {str(d): bool(-d < lo and hi < d) for d in MARGINS}


def tests() -> dict:
    view = ev.eval_view("test")
    y, clusters = cmp.reference("test")
    source = view["source"].to_numpy()
    pred = {m: ev.pred_view(m, "test") for m in [*cmp.BASELINES, cmp.STATICKD, CASCADE, SHORT_INPUT]}
    accuracy = {m: cmp.accuracy(y, p) for m, p in pred.items()}
    full, values = cmp.resampled(pred, y, clusters)
    out = {"primary": family(values, full)}
    for m, r in out["primary"].items():
        r["delta_accuracy"] = accuracy[cmp.STATICKD] - accuracy[m]
    equivalence = {m: dict(r) for m, r in out["primary"].items()}
    equivalence["cascade"] = cmp.compare(values[CASCADE] - values[cmp.TEACHER_8BIT],
                                         full[CASCADE] - full[cmp.TEACHER_8BIT], cmp.N_CI)
    cmp.add_holm(equivalence, tests=("tost_p",))
    out["equivalence"] = {m: {k: r[k] for k in ("delta", "ci90", "tost_p", "tost_p_holm")} | {"within": margins(r)}
                          for m, r in equivalence.items()}
    short = cmp.compare(values[SHORT_INPUT] - values[cmp.STATICKD], full[SHORT_INPUT] - full[cmp.STATICKD])
    out["input_length_512"] = {**short, "score": full[SHORT_INPUT], "within": margins(short)}

    # source-stratified bootstrap: macro-F1 over all articles and mean macro-F1 of the six sources
    main = {m: pred[m] for m in [*cmp.BASELINES, cmp.STATICKD]}
    pooled = {m: np.empty(cmp.B) for m in main}
    mean_source = {m: np.empty(cmp.B) for m in main}
    for b, parts in enumerate(cmp.stratified_samples(source, clusters)):
        i = np.concatenate(parts)
        for m, p in main.items():
            pooled[m][b] = ev.macro_f1(y[i], p[i])
            mean_source[m][b] = np.mean([ev.macro_f1(y[j], p[j]) for j in parts])
    out["source_stratified"] = family(pooled, full)
    per_source = {m: ev.grouped_macro_f1(y, p, source) for m, p in main.items()}
    out["mean_per_source"] = family(mean_source, per_source)
    out["mean_per_source_statickd"] = {"score": per_source[cmp.STATICKD], "ci95": cmp.interval(mean_source[cmp.STATICKD][:cmp.N_CI])}

    _, many = cmp.resampled(main, y, clusters, n_boot=20_000, seed=1)
    out["resamples_20000"] = family(many, full, 20_000)
    return out


def languages() -> dict:
    """StaticKD against other models over the 47 languages (macro-F1 per language, Wilcoxon signed-rank test)."""
    view = ev.eval_view("test")
    groups = [(lang, g.index.to_numpy()) for lang, g in view.groupby("lang")]
    y = view["y"].to_numpy()
    per = {m: np.array([ev.macro_f1(y[i], ev.pred_view(m, "test")[i]) for _, i in groups])
           for m in (cmp.STATICKD, cmp.TEACHER, "fasttext_kd_subword_quantized", "tfidf_svm_kd", "distilmbert_kd",
                     "model2vec_classifier_kd")}
    return {m: {"higher": int((per[cmp.STATICKD] > v).sum()), "lower": int((per[cmp.STATICKD] < v).sum()),
                "wilcoxon_p": float(stats.wilcoxon(per[cmp.STATICKD], v).pvalue)}
            for m, v in per.items() if m != cmp.STATICKD}


def run() -> dict:
    return {"scores": scores(), "tests": tests(), "languages": languages()}


def tables(res: dict) -> dict[str, pd.DataFrame]:
    ci = lambda r: f"{r['score']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]"  # noqa: E731
    main = pd.DataFrame([{
        "model": cmp.NAMES[m], "dev macro-F1": ci(r["dev"]), "dev accuracy": r["dev"]["accuracy"],
        "held-out agreement": r["heldout"]["score"] if "heldout" in r else np.nan, "test macro-F1": ci(r["test"]),
        "% of teacher": 100 * r["test"]["share_of_teacher"], "mean per source": r["test"]["mean_per_source"],
        "test accuracy": r["test"]["accuracy"], "macro-F1 per language": r["test"]["macro_f1_per_language"]}
        for m, r in res["scores"].items()]).set_index("model").round(3)
    t = res["tests"]
    paired = pd.DataFrame([{
        "compared model": cmp.NAMES[m], "StaticKD - model": cmp.text(r) + cmp.stars(r), "p (Holm)": r["p_holm"],
        "accuracy": r["delta_accuracy"], "stratified by source": cmp.text(t["source_stratified"][m]),
        "p (Holm), stratified": t["source_stratified"][m]["p_holm"], "mean per source": cmp.text(t["mean_per_source"][m]),
        "p (Holm), mean per source": t["mean_per_source"][m]["p_holm"], "p (Holm), 20,000 resamples": t["resamples_20000"][m]["p_holm"]}
        for m, r in t["primary"].items()]).set_index("compared model").round(3)
    names = {**cmp.NAMES, "cascade": "Cascade (threshold 0.9) - 8-bit teacher"}
    rows = [{"comparison": names[m], "difference": r["delta"], "90% interval": f"[{r['ci90'][0]:+.3f}, {r['ci90'][1]:+.3f}]",
             **{f"within {d}": r["within"][str(d)] for d in MARGINS}, "TOST p": r["tost_p"], "TOST p (Holm)": r["tost_p_holm"]}
            for m, r in t["equivalence"].items()]
    r = t["input_length_512"]
    rows.append({"comparison": "StaticKD with 512 tokens - StaticKD", "difference": r["delta"],
                 "90% interval": f"[{r['ci90'][0]:+.3f}, {r['ci90'][1]:+.3f}]",
                 **{f"within {d}": r["within"][str(d)] for d in MARGINS}, "TOST p": r["tost_p"]})
    lang = pd.DataFrame(res["languages"]).T.rename(index=cmp.NAMES)
    return {"main": main, "paired": paired, "equivalence": pd.DataFrame(rows).set_index("comparison").round(4), "languages": lang}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    result = run()
    cmp.publish("model_comparison", result, tables(result))
