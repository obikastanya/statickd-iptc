"""Results of the blind double annotation (100 articles) and of the blind mapping audit (section rules and
dataset categories), both labeled by two independent annotators (annotator_1, annotator_2).

Starts from the released labels in annotations/blind_double_annotation/ and annotations/mapping_audit/ of the data
record, the test-set manifest, and the released test predictions:

1. Articles: agreement of the two annotators on the main topic before adjudication (percent agreement, Cohen's
   kappa with a bootstrap interval, Krippendorff's alpha), agreement on the calibration articles, share of correct
   editorial labels (strict = the main topic, lenient = one of the central topics) per annotator and adjudicated,
   weighted by the editorial-label articles of each source as in the audit, agreement of the blind LLM labels with
   each annotator, and kappa of the editorial labels against each label set.
2. Mappings: agreement of the annotators on the 375 section rules and the 50 dataset categories, and how often the
   adjudicated topics confirm the authors' mapping (per rule and weighted by articles: test articles for section
   rules, articles in the original datasets for categories).
3. Models: accuracy against the editorial and the adjudicated labels of the 100 articles, the gain of every model
   and the paired differences of StaticKD (article bootstrap, 2,000 resamples, seed 0).
4. Sensitivity: the test articles whose label comes from a mapping that the adjudicated topics do not confirm are
   removed and the main paired comparisons of test macro-F1 are repeated (site-cluster bootstrap).

Bootstrap p-values follow the paper: (k + 1) / (B + 1) with B = 2,000 and ties counted in the tail. The agreement
intervals and the weighted shares draw from one random stream (seed 0) in the order of the code below.

Usage: python scripts/label_checks/blind_double_annotation.py
Output: LABEL_CHECKS_DIR/blind_double_annotation.json
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from statickd import annotations as ann  # noqa: E402
from statickd import evaluation as ev  # noqa: E402
from statickd.config import LABELS  # noqa: E402
from statickd.paths import LABEL_CHECKS_DIR  # noqa: E402
from statickd.testset import iptc_map as im  # noqa: E402

AN1, AN2 = "annotator_1", "annotator_2"
B = 2000
NONE = "none"          # a category that the authors dropped or that the annotators found not mappable to one topic
NOT_MAPPED = {"dropped", "not_mappable_to_one_topic"}
# The original analysis drew five bootstrap interval sets that the paper does not report, so the random sequence
# skips their draws here; every later interval then equals the published one.
SKIPPED_INTERVALS = 5
MODELS = {"teacher": "teacher", "StaticKD": "statickd", "Model2Vec classifier + KD": "model2vec_clf",
          "MiniLM-L6 + KD": "minilm_kd_t1", "DistilmBERT + KD": "distilmbert_kd", "TF-IDF + SVM + KD": "tfidf_svm_kd",
          "fastText + KD": "ft_kd_subword"}
STRONG = ["teacher", "MiniLM-L6 + KD", "DistilmBERT + KD", "StaticKD", "Model2Vec classifier + KD"]
WEAK = ["fastText + KD", "TF-IDF + SVM + KD"]

rng = np.random.default_rng(0)   # shared stream of the agreement intervals and weighted shares


def p_two(d) -> float:
    d = np.asarray(d)
    k = min((d <= 0).sum(), (d >= 0).sum())
    return float(min(1.0, 2 * (k + 1) / (len(d) + 1)))


def kappa_block(a, b) -> dict:
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    return {"n": int(len(a)), "percent_agreement": float((a == b).mean()), "kappa": float(ann.kappa(a, b)),
            "kappa_ci95": ann.bootstrap_statistic(ann.kappa, a, b, rng=rng),
            "krippendorff_alpha": float(ann.alpha_nominal(a, b))}


def weighted(df, col, pop) -> dict:
    est, ci = ann.weighted_rate(df, col, pop, rng)
    return {"weighted": est, "ci95": ci, "unweighted": float(df[col].mean()),
            "by_source": {s: float(df.loc[df.source == s, col].mean()) for s in pop}}


def topic_set(central, main) -> list:
    return sorted(set(central) | {main})


# ----------------------------------------------------------------------------- articles
def articles(df: pd.DataFrame, pop: dict) -> dict:
    for who in (AN1, AN2, "adjudicated"):
        df[f"{who}_all"] = [topic_set(c, m) for c, m in zip(df[f"{who}_central_topics"], df[f"{who}_main_topic"])]
        df[f"{who}_strict_check"] = df.editorial_label == df[f"{who}_main_topic"]
        df[f"{who}_lenient_check"] = [lab in s for lab, s in zip(df.editorial_label, df[f"{who}_all"])]
        for t in ("strict", "lenient"):   # the released correctness columns follow the same definition
            assert (df[f"{who}_{t}_check"] == df[f"{who}_{t}_correct"]).all(), f"{who}_{t}_correct"
    m1, m2, l1, l2 = df[f"{AN1}_main_topic"], df[f"{AN2}_main_topic"], df[f"{AN1}_all"], df[f"{AN2}_all"]
    cal = ann.calibration_labels().sort_values("calibration_item_id")
    res = {
        "annotators_before_adjudication": kappa_block(m1, m2),
        "lists_identical": float(np.mean([a == b for a, b in zip(l1, l2)])),
        "n_adjudicated": {"main_topic": int((m1 != m2).sum()),
                          "list_only": int(((m1 == m2) & (l1.map(tuple) != l2.map(tuple))).sum())},
        "calibration": kappa_block(cal[f"{AN1}_main_topic"], cal[f"{AN2}_main_topic"]),
        "editorial_correct_rate": {f"{who}_{t}": weighted(df, f"{who}_{t}_check", pop)
                                   for who in (AN1, AN2, "adjudicated") for t in ("strict", "lenient")},
    }
    for _ in range(SKIPPED_INTERVALS * B):
        rng.integers(0, len(df), len(df))
    res["llm_vs_annotators"] = {an: kappa_block(df[f"{an}_main_topic"], df.llm_main_topic) for an in (AN1, AN2)}
    res["editorial_label_kappa"] = {who: float(ann.kappa(df[f"{who}_main_topic"], df.editorial_label))
                                    for who in (AN1, AN2, "adjudicated", "llm")}
    return res


# ----------------------------------------------------------------------------- models
def gains(correct_a, correct_b, focus) -> dict:
    """Accuracy against the editorial (a) and adjudicated (b) labels, gains, and paired differences of StaticKD."""
    models = list(correct_a)
    n = len(next(iter(correct_a.values())))
    A = np.stack([correct_a[m] for m in models]).astype(float)
    Bm = np.stack([correct_b[m] for m in models]).astype(float)
    g_rng = np.random.default_rng(0)
    bA, bB = np.empty((B, len(models))), np.empty((B, len(models)))
    for k in range(B):
        i = g_rng.integers(0, n, n)
        bA[k], bB[k] = A[:, i].mean(1), Bm[:, i].mean(1)
    fa, fb = A.mean(1), Bm.mean(1)
    ix = {m: k for k, m in enumerate(models)}
    out = {"accuracy": {m: {"editorial": float(fa[ix[m]]), "adjudicated": float(fb[ix[m]]),
                            "gain": float(fb[ix[m]] - fa[ix[m]]),
                            "gain_ci95": [float(v) for v in np.percentile(bB[:1000, ix[m]] - bA[:1000, ix[m]], [2.5, 97.5])],
                            "gain_p": p_two(bB[:, ix[m]] - bA[:, ix[m]])} for m in models}, "delta": {}}
    s = ix["StaticKD"]
    for m in focus:
        k = ix[m]
        da, db = bA[:, s] - bA[:, k], bB[:, s] - bB[:, k]
        out["delta"][m] = {"editorial": {"delta": float(fa[s] - fa[k]), "ci95": [float(v) for v in np.percentile(da, [2.5, 97.5])], "p": p_two(da)},
                           "adjudicated": {"delta": float(fb[s] - fb[k]), "ci95": [float(v) for v in np.percentile(db, [2.5, 97.5])], "p": p_two(db)},
                           "change": {"delta": float((fb[s] - fb[k]) - (fa[s] - fa[k])),
                                      "ci95": [float(v) for v in np.percentile(db - da, [2.5, 97.5])], "p": p_two(db - da)}}
    tl, ot = [ix[m] for m in STRONG], [ix[m] for m in WEAK]
    g, gb = fb - fa, bB - bA
    d = gb[:, tl].mean(1) - gb[:, ot].mean(1)
    out["group"] = {"mean_gain_strong": float(g[tl].mean()), "mean_gain_weak": float(g[ot].mean()),
                    "difference": float(g[tl].mean() - g[ot].mean()),
                    "ci95": [float(v) for v in np.percentile(d, [2.5, 97.5])], "p": p_two(d)}
    return out


def models_on_adjudicated_labels(df: pd.DataFrame) -> dict:
    test = ev.eval_set("test")
    pos = pd.Series(np.arange(len(test)), index=test.doc_id.astype(str))
    rows = pos.loc[df.doc_id.astype(str)].to_numpy()
    y_ed = df.editorial_label.map(LABELS.index).to_numpy()
    y_adj = df.adjudicated_main_topic.map(LABELS.index).to_numpy()
    ca, cb = {}, {}
    for name, run in MODELS.items():
        pred = ev.load_logits(run, "test")[rows].argmax(1)
        ca[name], cb[name] = pred == y_ed, pred == y_adj
    return gains(ca, cb, ["teacher", "MiniLM-L6 + KD", "Model2Vec classifier + KD"])


# ----------------------------------------------------------------------------- mappings
def mapping_tables():
    rules, cats = ann.mapping_audit()
    for tab in (rules, cats):
        for c in ("authors_label", "annotator_1_label", "annotator_2_label", "adjudicated_label"):
            tab[c] = tab[c].map(lambda x: NONE if x in NOT_MAPPED else x)
        tab["author"], tab["final"] = tab["authors_label"], tab["adjudicated_label"]
        tab[AN1], tab[AN2] = tab["annotator_1_label"], tab["annotator_2_label"]
        assert (tab.loc[~tab.adjudicated, AN1] == tab.loc[~tab.adjudicated, AN2]).all()
        assert ((tab.author == tab.final) == tab.confirms_authors_label).all()
    return rules, cats


def mappings(rules: pd.DataFrame, cats: pd.DataFrame) -> dict:
    maps = {}
    for name, tab, w, col in (("section_rules", rules, "test_articles", "section_name"),
                              ("public_categories", cats, "raw_articles", "category")):
        block = {"n": int(len(tab)), "annotators": kappa_block(tab[AN1], tab[AN2])}
        for who in (AN1, AN2, "final"):
            agree = tab.author == tab[who]
            key = "adjudicated" if who == "final" else who
            block[f"authors_vs_{key}"] = {"rules_agree": int(agree.sum()), "share_rules": float(agree.mean()),
                                          "share_weighted_by_articles": float((tab[w] * agree).sum() / tab[w].sum()),
                                          "kappa": float(ann.kappa(tab.author, tab[who]))}
        dis = tab[tab.author != tab.final]
        block["not_confirmed"] = [{"id": r.mapping_item_id, "name": r[col], "authors": r.author, "adjudicated": r.final,
                                   AN1: r[AN1], AN2: r[AN2], "articles": int(r[w])} for _, r in dis.iterrows()]
        maps[name] = block
    used = cats[cats.author != NONE]   # categories that reach the test set: mapped by the authors
    maps["public_categories"]["mapped_by_authors"] = {"n": int(len(used)), "confirmed": int((used.author == used.final).sum())}
    dropped = cats[cats.author == NONE]
    maps["public_categories"]["dropped_by_authors"] = {
        "n": int(len(dropped)), "adjudicated_also_not_mapped": int((dropped.final == NONE).sum()),
        "adjudicated_maps_to_topic": [{"name": r.category, "adjudicated": r.final}
                                      for _, r in dropped[dropped.final != NONE].iterrows()]}
    return maps


# ----------------------------------------------------------------------------- sensitivity
def section_rules_of(test_cc: pd.DataFrame) -> list:
    """For every CC-NEWS test article the set of rule keys (language scope, section name) that produced its label."""
    out = []
    for sl, lang in zip(test_cc.original_label, test_cc.lang):
        try:
            secs = json.loads(sl)
        except (TypeError, ValueError):
            secs = [sl]
        if isinstance(secs, str):
            secs = [secs]
        used = set()
        for s in secs:
            s2 = im.normalise(str(s))
            if not s2:
                continue
            if lang in im.LANG_TERMS and s2 in im.LANG_TERMS[lang]:
                if im.LANG_TERMS[lang][s2] is not None:
                    used.add((lang, s2))
            elif s2 in im._LOOKUP:
                used.add(("all", s2))
            else:
                st = re.sub(im._GENERIC, " ", s2).strip()
                if st in im._LOOKUP:
                    used.add(("all", st))
        out.append(used)
    return out


def sensitivity(rules: pd.DataFrame, cats: pd.DataFrame) -> dict:
    tv = ev.eval_view("test")
    y, cl = tv.y.to_numpy(), tv.cluster.to_numpy()
    bad_rules = {(r.language_scope, r.section_name) for r in rules.itertuples() if r.author != r.final}
    bad_pub = {(s, r.category.strip().lower()) for r in cats.itertuples()
               if r.author != NONE and r.author != r.final for s in r.sources}
    drop = np.zeros(len(tv), bool)
    cc = (tv.source == "ccnews_jsonld").to_numpy()
    for j, used in zip(np.flatnonzero(cc), section_rules_of(tv[cc])):
        if used & bad_rules:
            drop[j] = True
    for j, (s, lab) in enumerate(zip(tv.source, tv.original_label)):
        if (s, str(lab).strip().lower()) in bad_pub:
            drop[j] = True
    keep = ~drop
    sens = {"n_removed": int(drop.sum()), "removed_by_source": tv[drop].source.value_counts().to_dict()}
    if drop.any():
        preds = {m: ev.pred_view(run, "test") for m, run in MODELS.items()}
        full = {m: ev.macro_f1(y[keep], p[keep]) for m, p in preds.items()}
        vals = {m: np.empty(B) for m in preds}
        for k, idx in enumerate(ev.bootstrap_samples(int(keep.sum()), cl[keep], B, 0)):
            yk = y[keep][idx]
            for m, p in preds.items():
                vals[m][k] = ev.macro_f1(yk, p[keep][idx])
        sens["macro_f1"] = {m: {"all": float(ev.macro_f1(y, preds[m])), "confirmed_only": float(full[m])} for m in preds}
        sens["statickd_minus"] = {}
        for m in preds:
            if m == "StaticKD":
                continue
            d = vals["StaticKD"] - vals[m]
            sens["statickd_minus"][m] = {"delta": float(full["StaticKD"] - full[m]),
                                         "ci95": [float(v) for v in np.percentile(d, [2.5, 97.5])], "p": p_two(d)}
    return sens


def main():
    pop = ann.audit_population()
    df = ann.blind_double_labels().sort_values("annotation_item_id").reset_index(drop=True)
    res = {"articles": articles(df, pop)}
    res["models_on_adjudicated_labels"] = models_on_adjudicated_labels(df)
    rules, cats = mapping_tables()
    res["mappings"] = mappings(rules, cats)
    res["sensitivity_unconfirmed_mappings"] = sensitivity(rules, cats)
    LABEL_CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    out = LABEL_CHECKS_DIR / "blind_double_annotation.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf8")

    a = res["articles"]["annotators_before_adjudication"]
    print(f"annotators: agreement {a['percent_agreement']:.2f}  kappa {a['kappa']:.3f} {a['kappa_ci95']}  "
          f"alpha {a['krippendorff_alpha']:.3f}")
    for k, v in res["articles"]["editorial_correct_rate"].items():
        print(f"  {k:22s} weighted {v['weighted']:.3f} {v['ci95']}")
    for k, v in res["articles"]["llm_vs_annotators"].items():
        print(f"  LLM vs {k}: kappa {v['kappa']:.3f} {v['kappa_ci95']}")
    for k in ("section_rules", "public_categories"):
        m = res["mappings"][k]
        print(f"{k}: kappa {m['annotators']['kappa']:.3f} {m['annotators']['kappa_ci95']}  "
              f"authors confirmed {m['authors_vs_adjudicated']['rules_agree']}/{m['n']}")
    s = res["sensitivity_unconfirmed_mappings"]
    print(f"sensitivity: {s['n_removed']} test articles removed")
    print("wrote", out)


if __name__ == "__main__":
    main()
