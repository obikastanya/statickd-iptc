"""Robustness of the model comparison on the test set (Section 6.7, Table S12).

* leave one source out: rank of StaticKD among 11 models;
* at most five articles per site and topic in each language;
* without the articles from BBC sites whose language has BBC articles in the distillation data;
* without the articles of the section rules that the blind mapping audit did not confirm;
* predictions limited to the topics that occur in the source of the article (Table S12);
* accuracy of the teacher on newsroom sections and on human labels in English and French (Section 6.1).

Usage (from the project root): python scripts/analyses/robustness_checks.py
Output: results/analyses/robustness_checks.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from statickd import analysis as an  # noqa: E402
from statickd import annotations as ann  # noqa: E402
from statickd import comparisons as cmp  # noqa: E402
from statickd import evaluation as ev  # noqa: E402
from statickd.config import NUM_LABELS  # noqa: E402
from statickd.data import load_distillation_pool  # noqa: E402

LEAVE_ONE_OUT = [cmp.TEACHER, "minilm_l6_kd", "distilmbert_kd", "model2vec_classifier_kd", "tfidf_svm_kd", "fasttext_kd_subword",
                 "fasttext_kd_word", "fasttext_kd_subword_quantized", "sdstyle_kd_0_13b_seed0", "sdstyle_kd_0_27b_seed0", cmp.STATICKD]
LIGHT = ["tfidf_svm_kd", "fasttext_kd_subword", "fasttext_kd_word", "fasttext_kd_subword_quantized"]
CAPPED = [cmp.TEACHER, "minilm_l6_kd", "distilmbert_kd", "model2vec_classifier_kd", "tfidf_svm_kd", "fasttext_kd_subword_quantized",
          "fasttext_gpt4o_subword", cmp.STATICKD]
LIMITED = [cmp.TEACHER, "minilm_l6_kd", "distilmbert_kd", "model2vec_classifier_kd", "tfidf_svm_kd", "fasttext_kd_subword",
           "sdstyle_kd_0_13b_seed0", cmp.STATICKD]          # rows of Table S12
BBC_HOSTS = {"bbc.com", "bbc.co.uk"}


def host(domain) -> str:
    domain = "" if pd.isna(domain) else str(domain).lower().strip()
    return domain[4:] if domain.startswith("www.") else domain


def subset(keep: np.ndarray, models, y, clusters, pred) -> dict:
    """StaticKD minus each model on the articles of a boolean mask."""
    full, values = cmp.resampled({m: pred[m][keep] for m in [cmp.STATICKD, *models]}, y[keep], clusters[keep])
    return {"n": int(keep.sum()), "n_removed": int((~keep).sum()), "macro_f1": full,
            "statickd - model": {m: cmp.compare(values[cmp.STATICKD] - values[m], full[cmp.STATICKD] - full[m]) for m in models}}


def limited_topics(view, y, clusters) -> dict:
    source = view["source"].to_numpy()
    allowed = np.zeros((len(y), NUM_LABELS), bool)
    for s in np.unique(source):
        allowed[np.ix_(source == s, np.unique(y[source == s]))] = True
    models = [*cmp.BASELINES, cmp.STATICKD]
    pred = {m: np.where(allowed, ev.logits_view(m, "test"), -np.inf).argmax(1) for m in models}
    full, values = cmp.resampled(pred, y, clusters)
    sizes = {s: float((source == s).mean()) for s in np.unique(source)}
    per_source = lambda p: {s: ev.macro_f1(y[source == s], p[source == s]) for s in sizes}  # noqa: E731
    out = {"models": {}, "statickd - model": cmp.add_holm(
        {m: cmp.compare(values[cmp.STATICKD] - values[m], full[cmp.STATICKD] - full[m], cmp.N_CI) for m in cmp.BASELINES}, tests=("p",))}
    for m in models:
        free = ev.pred_view(m, "test")
        a, b = per_source(free), per_source(pred[m])
        out["models"][m] = {"macro_f1_all": ev.macro_f1(y, free), "accuracy_all": cmp.accuracy(y, free), "macro_f1": full[m],
                            "ci95": cmp.interval(values[m][:cmp.N_CI]), "accuracy": cmp.accuracy(y, pred[m]),
                            "mean_per_source_all": float(np.mean(list(a.values()))), "weighted_per_source_all": sum(a[s] * w for s, w in sizes.items()),
                            "mean_per_source": float(np.mean(list(b.values()))), "weighted_per_source": sum(b[s] * w for s, w in sizes.items())}
    return out


def label_types() -> dict:
    """Accuracy of the teacher on newsroom sections and on human labels of the same language."""
    en, test = ev.eval_set("valid_en_silver"), ev.eval_set("test")
    pred = ev.load_pred(cmp.TEACHER, "test")
    on = lambda mask: {"n": int(mask.sum()), "accuracy": cmp.accuracy(test["y"][mask], pred[mask])}  # noqa: E731
    human, section = test["label_origin"] == "human_annotation", test["label_origin"] == "publisher_section_jsonld"
    return {"en": {"newsroom sections": {"n": len(en), "accuracy": cmp.accuracy(en["y"], ev.load_pred(cmp.TEACHER, "valid_en_silver"))},
                   "human labels": on(((test["lang"] == "en") & human).to_numpy())},
            "fr": {"newsroom sections": on(((test["lang"] == "fr") & section).to_numpy()),
                   "human labels": on(((test["lang"] == "fr") & human).to_numpy())}}


def run() -> dict:
    view = ev.eval_view("test")
    y, clusters = cmp.reference("test")
    source = view["source"].to_numpy()
    pred = {m: ev.pred_view(m, "test") for m in [*cmp.BASELINES, cmp.STATICKD]}
    out = {}

    left_out = {"none": np.ones(len(y), bool), **{s: source != s for s in np.unique(source)}}
    scores = pd.DataFrame({s: {m: ev.macro_f1(y[k], pred[m][k]) for m in LEAVE_ONE_OUT} for s, k in left_out.items()}).T
    rank = scores.rank(axis=1, ascending=False)[cmp.STATICKD]
    out["leave_one_source_out"] = {"macro_f1": scores.T.to_dict(), "rank_of_statickd": rank.astype(int).to_dict(),
                                   "smallest_lead_over_fasttext_and_tfidf": float((scores[[cmp.STATICKD]].to_numpy() - scores[LIGHT]).min().min())}

    cap = an.cap_per_site(ev.eval_set("test"), 5)
    capped = {m: ev.macro_f1(y[cap], pred[m][cap]) for m in CAPPED}
    order = lambda s: sorted(CAPPED, key=lambda m: -s[m])  # noqa: E731
    out["five_per_site"] = {"n": len(cap), "macro_f1": capped, "same_order": order(capped) == order({m: ev.macro_f1(y, pred[m]) for m in CAPPED})}

    pool = load_distillation_pool()
    pool = pool[pool["source"] != "emmediatopic"]
    seen = {(host(d), lang) for d, lang in pool[["domain", "lang"]].drop_duplicates().itertuples(index=False)}
    pairs = [(host(d), lang) for d, lang in zip(view["domain"], view["lang"])]
    out["without_seen_bbc_sites"] = subset(np.array([not (p[0] in BBC_HOSTS and p in seen) for p in pairs]),
                                           [cmp.TEACHER, "minilm_l6_kd", "model2vec_classifier_kd"], y, clusters, pred)
    block = subset(~ann.unconfirmed_mapping_articles(view), list(cmp.BASELINES), y, clusters, pred)
    cmp.add_holm(block["statickd - model"], tests=("p",))
    out["without_unconfirmed_rules"] = block
    out["limited_topics"] = limited_topics(view, y, clusters)
    out["label_types"] = label_types()
    return out


def tables(res: dict) -> dict[str, pd.DataFrame]:
    loo = pd.DataFrame(res["leave_one_source_out"]["macro_f1"]).rename(index=cmp.NAMES)
    loo.loc["rank of StaticKD"] = res["leave_one_source_out"]["rank_of_statickd"]
    subsets = {"five articles per site": res["five_per_site"]["macro_f1"], "without seen BBC sites": res["without_seen_bbc_sites"]["macro_f1"],
               "without unconfirmed rules": res["without_unconfirmed_rules"]["macro_f1"]}
    lim, rows = res["limited_topics"], []
    for m in LIMITED:
        r, d = lim["models"][m], lim["statickd - model"].get(m)
        rows.append({"model": cmp.NAMES[m], "macro-F1, all topics": r["macro_f1_all"], "accuracy, all topics": r["accuracy_all"],
                     "macro-F1": f"{r['macro_f1']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]", "accuracy": r["accuracy"],
                     "StaticKD - model": cmp.text(d) if d else "", "p (Holm)": d["p_holm"] if d else np.nan,
                     "per source, all topics": f"{r['mean_per_source_all']:.3f} / {r['weighted_per_source_all']:.3f}",
                     "per source": f"{r['mean_per_source']:.3f} / {r['weighted_per_source']:.3f}"})
    changes = pd.DataFrame([{"check": k, "StaticKD minus": cmp.NAMES[m], "difference": cmp.text(r), "p": r["p"], "p (Holm)": r.get("p_holm")}
                            for k in ("without_seen_bbc_sites", "without_unconfirmed_rules") for m, r in res[k]["statickd - model"].items()])
    types = pd.DataFrame([{"language": lang, "labels": k, **r} for lang, b in res["label_types"].items() for k, r in b.items()])
    return {"leave_one_source_out": loo.round(3), "subsets": pd.DataFrame(subsets).rename(index=cmp.NAMES).round(4),
            "subset_tests": changes.set_index(["check", "StaticKD minus"]).round(4),
            "limited_topics": pd.DataFrame(rows).set_index("model").round(3), "label_types": types.set_index(["language", "labels"]).round(3)}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    result = run()
    cmp.publish("robustness_checks", result, tables(result))
