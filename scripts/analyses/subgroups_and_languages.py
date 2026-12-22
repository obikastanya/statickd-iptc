"""Results by subgroup, source, language, and topic (Tables S9, S10, and S11, Section S4.3).

Token coverage is the share of tokens in the test articles of a language that occur at least 10 times in the distillation
data. The seven tests of Section S4.3 are corrected together with Holm. The first run counts the tokens of the distillation
data, which takes a few minutes. The counts are then cached.

Usage (from the project root): python scripts/analyses/subgroups_and_languages.py
Output: results/analyses/subgroups_and_languages.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import precision_recall_fscore_support  # noqa: E402

from statickd import analysis as an  # noqa: E402
from statickd import comparisons as cmp  # noqa: E402
from statickd import evaluation as ev  # noqa: E402
from statickd.config import LABELS, NUM_LABELS  # noqa: E402
from statickd.data import load_distillation_pool, softmax  # noqa: E402
from statickd.paths import STATICKD_MODEL  # noqa: E402
from statickd.student import StaticKDModel, encode, token_counts  # noqa: E402

MODELS = [cmp.TEACHER, "minilm_l6_kd", "distilmbert_kd", "model2vec_classifier_kd", "tfidf_svm_kd", "fasttext_kd_subword_quantized",
          "fasttext_gpt4o_subword", cmp.STATICKD]
OTHERS = ["sdstyle_kd_0_13b_seed0", cmp.STAGE1, "frequency_pruning_absorption_335441", "statickd_frozen_embeddings"]
SOURCES = ["ccnews_jsonld", "masakhanews", "l3cube_indic", "mnds", "bangla_plos", "indonews"]
GROUPS = {"label_origin": list(an.ORIGIN_NAMES), **{k: an.GROUP_ORDER[k] for k in ("distil_tier", "region", "xlmr", "diversity_tier")}}
SCRIPT_GROUPS = {"Cyrillic": "be bg kk ky mk mn ru sr uk", "Arabic": "ar fa ps ur", "Indic": "bn gu hi kn ml mr ne or pa ta te",
                 "East and Southeast Asian": "ja ko my th zh", "other": "am hy ka he el"}
MIN_COUNT = 10          # a token is covered if it occurs at least this often in the distillation data


def by_group(test: pd.DataFrame, columns: dict) -> dict:
    y = test["y"].to_numpy()
    pred = {m: ev.load_pred(m, "test") for m in [*MODELS, *OTHERS]}
    out = {}
    for column, values in columns.items():
        for v in values:
            k = (test[column] == v).to_numpy()
            out.setdefault(column, {})[v] = {"n": int(k.sum()), "languages": int(test["lang"][k].nunique()),
                                             "macro_f1": {m: ev.macro_f1(y[k], p[k]) for m, p in pred.items()}}
    return out


def within_sources(test: pd.DataFrame) -> dict:
    """StaticKD minus three models within each source (sites are resampled where web addresses exist)."""
    out = {}
    for s in SOURCES:
        k = np.flatnonzero(test["source"] == s)
        y, clusters = test["y"].to_numpy()[k], test["cluster"].to_numpy()[k]
        runs = [cmp.STATICKD, cmp.TEACHER, "minilm_l6_kd", "model2vec_classifier_kd"]
        groups = clusters if len(np.unique(clusters)) > 1 else None
        full, values = cmp.resampled({m: ev.load_pred(m, "test")[k] for m in runs}, y, groups)
        out[s] = {"n": len(k), "effective_clusters": ev.effective_clusters(clusters), "statickd": full[cmp.STATICKD],
                  **{m: cmp.compare(values[cmp.STATICKD] - values[m], full[cmp.STATICKD] - full[m]) for m in runs[1:]}}
    return out


def by_language(test: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
    model = StaticKDModel(STATICKD_MODEL)
    covered = token_counts(STATICKD_MODEL) >= MIN_COUNT
    pred = {m: ev.load_pred(m, "test") for m in [*MODELS, *OTHERS]}
    rows = []
    for lang, g in test.groupby("lang"):
        i, y = g.index.to_numpy(), g["y"].to_numpy()
        ids = np.concatenate(encode(model.tokenizer, g["text"].tolist(), model.max_tokens))
        rows.append({"lang": lang, "n": len(g), "distillation_articles": int(info.loc[lang, "distil_docs"]),
                     "in_xlmr": lang in an.XLMR_LANGS, "token_coverage": float(covered[ids].mean()),
                     **{m: cmp.accuracy(y, p[i]) for m, p in pred.items()}})
    table = pd.DataFrame(rows).set_index("lang")
    table["gap"] = table[cmp.STATICKD] - table[cmp.TEACHER]
    return table


def language_factors(languages: pd.DataFrame, pool: pd.DataFrame) -> dict:
    """Section S4.3: seven tests that relate the performance per language to properties of the language."""
    held = ev.eval_view("heldout")
    frame = pd.DataFrame({"lang": held["lang"].to_numpy(), "agree": ev.pred_view(cmp.STATICKD, "heldout") == held["y"].to_numpy(),
                          "confidence": softmax(np.stack(held["teacher_logits"].to_numpy())).max(1)})
    f = frame.groupby("lang").agg(agree=("agree", "mean"), confidence=("confidence", "mean"), n=("agree", "size"))
    f = f[f["n"] >= 20]
    f["data"] = pool["lang"].value_counts().reindex(f.index).fillna(0)
    f["sites"] = pool[pool["source"] != "emmediatopic"].groupby("lang")["domain"].nunique().reindex(f.index).fillna(0)
    script = {l: s for s, langs in SCRIPT_GROUPS.items() for l in langs.split()}
    f["script"] = [script.get(l, "Latin") for l in f.index]
    data = np.log1p(languages["distillation_articles"])
    tests = {"agreement and amount of distillation data (log), held-out": stats.spearmanr(np.log1p(f["data"]), f["agree"]),
             "agreement and number of training sites, held-out": stats.spearmanr(f["sites"], f["agree"]),
             "agreement and teacher confidence, held-out": stats.spearmanr(f["confidence"], f["agree"]),
             "agreement and writing script, held-out": stats.kruskal(*[g["agree"].to_numpy() for _, g in f.groupby("script")]),
             "accuracy gap and amount of distillation data (log), test": stats.spearmanr(data, languages["gap"]),
             "accuracy and token coverage, test": stats.spearmanr(languages["token_coverage"], languages[cmp.STATICKD]),
             "accuracy gap and token coverage, test": stats.spearmanr(languages["token_coverage"], languages["gap"])}
    adjusted = ev.holm([t.pvalue for t in tests.values()])
    return {"n_languages": {"held-out": len(f), "test": len(languages)},
            "tests": {k: {"statistic": float(t.statistic), "p": float(t.pvalue), "p_holm": float(h)}
                      for (k, t), h in zip(tests.items(), adjusted)}}


def topics(test: pd.DataFrame) -> dict:
    y = test["y"].to_numpy()
    out = {"articles": dict(zip(LABELS, np.bincount(y, minlength=NUM_LABELS).tolist())), "scores": {}}
    for m in (cmp.STATICKD, cmp.TEACHER, "minilm_l6_kd"):
        p, r, f, _ = precision_recall_fscore_support(y, ev.load_pred(m, "test"), labels=range(NUM_LABELS), zero_division=0)
        out["scores"][m] = {k: dict(zip(LABELS, map(float, v))) for k, v in (("precision", p), ("recall", r), ("f1", f))}
    cm = ev.confusion(y, ev.load_pred(cmp.STATICKD, "test"), normalise=True)
    np.fill_diagonal(cm, 0)
    top = np.argsort(-cm.ravel())[:5]
    out["largest_errors_of_statickd"] = [{"topic": LABELS[i // NUM_LABELS], "predicted": LABELS[i % NUM_LABELS], "share": float(cm.ravel()[i])} for i in top]
    return out


def run() -> dict:
    pool = load_distillation_pool()
    test = ev.eval_set("test")
    info = an.language_info(test, pool["lang"].value_counts())
    test = test.join(info[["region", "distil_tier", "xlmr", "diversity_tier"]], on="lang")
    languages = by_language(test, info)
    outside = languages[~languages["in_xlmr"] & (languages["distillation_articles"] == 0)]
    return {"groups": by_group(test, GROUPS), "sources": by_group(test, {"source": SOURCES})["source"], "within_sources": within_sources(test),
            "languages": languages.reset_index().to_dict(orient="records"), "factors": language_factors(languages, pool), "topics": topics(test),
            "outside_xlmr_without_distillation_data": {"languages": sorted(outside.index), cmp.STATICKD: float(outside[cmp.STATICKD].mean()),
                                                       cmp.TEACHER: float(outside[cmp.TEACHER].mean())}}


def tables(res: dict) -> dict[str, pd.DataFrame]:
    short = {**cmp.NAMES, "fasttext_gpt4o_subword": "fastText, GPT-4o labels"}
    row = lambda name, r: {"group": name, "articles": r["n"], "languages": r["languages"],  # noqa: E731
                           **{short[m]: r["macro_f1"][m] for m in MODELS},
                           "% of teacher": 100 * r["macro_f1"][cmp.STATICKD] / r["macro_f1"][cmp.TEACHER]}
    groups = pd.DataFrame([row(f"{an.ORIGIN_NAMES.get(v, v)}", r) | {"property": c} for c, b in res["groups"].items() for v, r in b.items()])
    sources = pd.DataFrame([row(an.SOURCE_NAMES[s], r) for s, r in res["sources"].items()])
    within = pd.DataFrame([{"source": an.SOURCE_NAMES[s], "articles": r["n"], "effective clusters": round(r["effective_clusters"], 1),
                            "StaticKD": round(r["statickd"], 3), **{f"- {cmp.NAMES[m]}": cmp.text(r[m]) for m in (cmp.TEACHER, "minilm_l6_kd", "model2vec_classifier_kd")}}
                           for s, r in res["within_sources"].items()])
    t = res["topics"]
    topic = pd.DataFrame({"articles": t["articles"], **{f"{cmp.NAMES[m]}: {k}": v for m, b in t["scores"].items() for k, v in b.items()}})
    lang = pd.DataFrame(res["languages"]).set_index("lang")
    lang.insert(0, "language", [an.LANGUAGE_NAMES[x] for x in lang.index])
    return {"groups": groups.set_index(["property", "group"]).round(3), "sources": sources.set_index("group").round(3),
            "within_sources": within.set_index("source"), "factors": pd.DataFrame(res["factors"]["tests"]).T.round(3), "topics": topic.round(3),
            "languages": lang[["language", "n", "distillation_articles", "token_coverage", cmp.TEACHER, cmp.STAGE1, cmp.STATICKD,
                               "frequency_pruning_absorption_335441", "gap"]].round(3)}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    result = run()
    cmp.publish("subgroups_and_languages", result, tables(result))
    for k in ("outside_xlmr_without_distillation_data",):
        print(k, result[k])
    print("largest errors", result["topics"]["largest_errors_of_statickd"])
