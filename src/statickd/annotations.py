"""Labels of the three label-quality checks and the estimators of the article-level audit.

The released data record holds the labels in `annotations/` (statickd.paths.ANNOTATIONS_DIR):

* `article_audit/audit_items.csv`: 300 test articles with editorial labels, audited with a blind LLM annotator, a
  blind LLM adjudicator, a spot check, and author decisions (protocol: docs/label_audit_protocol.md);
* `blind_double_annotation/article_labels.csv`: 100 further articles labeled by two independent annotators;
* `mapping_audit/section_rule_labels.csv` and `public_category_labels.csv`: the section rules and dataset categories
  labeled by the same two annotators.

Lists inside a cell are separated by `;` and yes/no fields use `yes` and `no`; the loaders below return Python lists
and booleans. The audit estimator weights each source by its number of editorial-label articles in the test set:

    acc_s = P_s(agree) * (1 - e) + P_s(disagree) * P_s(editorial label correct | disagree)

where `agree` means that the blind LLM label equals the editorial label (an unusable article counts as a
disagreement), `e` is the error rate of the spot check pooled over sources, and the strict share counts `correct`
while the lenient share also counts `both_acceptable`. The 95% interval comes from a stratified bootstrap (2,000
resamples of the articles within each source, seed 20261122).
"""
from __future__ import annotations

import copy
from functools import lru_cache

import numpy as np
import pandas as pd

from statickd.config import LABELS
from statickd.paths import ARTICLE_AUDIT_DIR, BLIND_DOUBLE_ANNOTATION_DIR, MAPPING_AUDIT_DIR, TEST_MANIFEST

AUDIT_ORIGINS = ("publisher_section_jsonld", "publisher_category")       # label origins of the editorial labels
AUDIT_STRATA = {"ccnews_jsonld": 200, "l3cube_indic": 70, "bangla_plos": 15, "indonews": 15}   # audited articles
RESOLVED = ("correct", "wrong", "both_acceptable")
N_BOOT, SEED_BOOT = 2000, 20261122

# Models of the descriptive model check: display name -> internal run name (statickd.runs)
AUDIT_MODELS = {"teacher": "teacher", "StaticKD": "statickd", "Model2Vec classifier + KD": "model2vec_clf",
                "MiniLM-L6 + KD": "minilm_kd_t1", "DistilmBERT + KD": "distilmbert_kd",
                "TF-IDF + SVM + KD": "tfidf_svm_kd", "fastText + KD": "ft_kd_subword"}

STATUS_COLUMNS = {"prespecified": "status_prespecified", "final": "status_final"}


# ----------------------------------------------------------------------------- reading
def _split(value: str) -> list[str]:
    return [x for x in str(value).split(";") if x != ""]


def _read(path, list_columns=(), int_columns=()) -> pd.DataFrame:
    """A released CSV with `;`-lists parsed to lists, yes/no columns to bool and empty cells to missing values."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in df.columns:
        if c in list_columns:
            df[c] = df[c].map(_split)
        elif c in int_columns:
            df[c] = df[c].astype(int)
        elif len(df) and df[c].isin(["yes", "no"]).all():
            df[c] = df[c].eq("yes")
        else:
            df[c] = df[c].where(df[c] != "", None)
    return df


def audit_items() -> pd.DataFrame:
    """annotations/article_audit/audit_items.csv (300 rows in audit_item_id order); `final_labels` is a list."""
    return _read(ARTICLE_AUDIT_DIR / "audit_items.csv", list_columns=("final_labels",))


def blind_double_labels() -> pd.DataFrame:
    """annotations/blind_double_annotation/article_labels.csv (100 rows); the central-topic columns are lists."""
    lists = ("annotator_1_central_topics", "annotator_2_central_topics", "adjudicated_central_topics",
             "llm_central_topics")
    return _read(BLIND_DOUBLE_ANNOTATION_DIR / "article_labels.csv", list_columns=lists)


def calibration_labels() -> pd.DataFrame:
    """annotations/blind_double_annotation/calibration_labels.csv (10 rows, not part of the analysis)."""
    lists = ("annotator_1_central_topics", "annotator_2_central_topics", "agreed_central_topics")
    return _read(BLIND_DOUBLE_ANNOTATION_DIR / "calibration_labels.csv", list_columns=lists)


def mapping_audit() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(section_rule_labels.csv, public_category_labels.csv) of annotations/mapping_audit/."""
    rules = _read(MAPPING_AUDIT_DIR / "section_rule_labels.csv", list_columns=("article_languages",),
                  int_columns=("test_articles",))
    categories = _read(MAPPING_AUDIT_DIR / "public_category_labels.csv", list_columns=("sources", "article_languages"),
                       int_columns=("raw_articles",))
    return rules, categories


def audit_final_labels() -> dict[str, list[str]]:
    """doc_id -> verified final labels of the 300 audited articles (two labels for a multi-topic article)."""
    df = audit_items()
    return dict(zip(df["doc_id"], df["final_labels"]))


@lru_cache(maxsize=1)
def audit_population() -> dict[str, int]:
    """Number of test articles with an editorial label per source (the weights of the audit estimate), in the
    order of AUDIT_STRATA."""
    m = pd.read_csv(TEST_MANIFEST, dtype=str, keep_default_na=False, usecols=["source", "label_origin"])
    counts = m[m["label_origin"].isin(AUDIT_ORIGINS)]["source"].value_counts()
    return {s: int(counts[s]) for s in AUDIT_STRATA}


# ----------------------------------------------------------------------------- audit estimate
def audit_frame(status: str = "final") -> pd.DataFrame:
    """The audited articles with the columns used by the estimator: source, agree, spot, status."""
    df = audit_items()
    return pd.DataFrame({"audit_item_id": df["audit_item_id"], "doc_id": df["doc_id"], "source": df["source"],
                         "agree": df["llm_label_matches_editorial"].astype(bool),
                         "spot": df["in_spot_check"].astype(bool), "status": df[STATUS_COLUMNS[status]]})


def estimate(df: pd.DataFrame, pop: dict[str, int], status_col: str = "status") -> dict:
    """Weighted share of correct editorial labels (strict, lenient) of one set of audited articles."""
    spot = df[df["spot"]]
    sp_res = spot[spot[status_col].isin(RESOLVED)]
    e = float((sp_res[status_col] == "wrong").mean()) if len(sp_res) else 0.0
    dis_all = df[~df["agree"]]
    res_all = dis_all[dis_all[status_col].isin(RESOLVED)]
    pooled = ((res_all[status_col] == "correct").mean() if len(res_all) else np.nan,
              res_all[status_col].isin(["correct", "both_acceptable"]).mean() if len(res_all) else np.nan)
    per, tot_w = {}, sum(pop.values())
    strict = lenient = 0.0
    for s in AUDIT_STRATA:
        d = df[df["source"] == s]
        if not len(d):
            continue
        pa = d["agree"].mean()
        dis = d[~d["agree"]]
        res = dis[dis[status_col].isin(RESOLVED)]
        if len(res):
            cs, cl, fb = (res[status_col] == "correct").mean(), res[status_col].isin(["correct", "both_acceptable"]).mean(), False
        else:   # no resolved disagreement in this source: pooled value over sources
            cs, cl, fb = pooled[0], pooled[1], True
        if len(dis) == 0:
            cs = cl = 0.0
        acc_s, acc_l = pa * (1 - e) + (1 - pa) * cs, pa * (1 - e) + (1 - pa) * cl
        per[s] = {"p_agree": float(pa), "p_section_correct_given_disagree_strict": float(cs),
                  "p_section_correct_given_disagree_lenient": float(cl), "n_resolved_disagree": int(len(res)),
                  "pooled_fallback": fb, "acc_strict": float(acc_s), "acc_lenient": float(acc_l)}
        strict += pop[s] / tot_w * acc_s
        lenient += pop[s] / tot_w * acc_l
    return {"spot_error": e, "strata": per, "acc_strict": float(strict), "acc_lenient": float(lenient)}


def bootstrap(df: pd.DataFrame, pop: dict[str, int], status_col: str = "status") -> dict:
    """95% interval of the estimate: articles resampled with replacement within each source."""
    rng = np.random.default_rng(SEED_BOOT)
    groups = {s: df[df["source"] == s] for s in AUDIT_STRATA}
    st, le = [], []
    for _ in range(N_BOOT):
        parts = [g.iloc[rng.integers(0, len(g), len(g))] for g in groups.values() if len(g)]
        r = estimate(pd.concat(parts), pop, status_col)
        st.append(r["acc_strict"])
        le.append(r["acc_lenient"])
    q = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]  # noqa: E731
    return {"acc_strict_ci": q(st), "acc_lenient_ci": q(le)}


@lru_cache(maxsize=2)
def _audit_estimate(status: str) -> dict:
    df, pop = audit_frame(status), audit_population()
    out = estimate(df, pop)
    out.update(bootstrap(df, pop))
    return out


def audit_estimate(status: str = "final") -> dict:
    """Share of correct editorial labels with 95% intervals, for the "prespecified" or the "final" status.

    Keys: acc_strict, acc_lenient, acc_strict_ci, acc_lenient_ci ([lo, hi]), spot_error, and strata
    {source: {acc_strict, acc_lenient, p_agree, ...}}."""
    if status not in STATUS_COLUMNS:
        raise ValueError(f"status must be one of {list(STATUS_COLUMNS)}")
    return copy.deepcopy(_audit_estimate(status))


# ----------------------------------------------------------------------------- model check
def model_check(doc_ids, editorial_labels, verified_labels, models: dict[str, str] = AUDIT_MODELS) -> dict:
    """Accuracy of each model against the editorial label and against a list of verified labels per article
    (a prediction counts as correct when it is one of the verified labels; empty lists are left out)."""
    from statickd import evaluation as ev

    test = ev.eval_set("test")
    pos = pd.Series(np.arange(len(test)), index=test["doc_id"].astype(str))
    rows = pos.loc[[str(d) for d in doc_ids]].to_numpy()
    y_sec = np.array([LABELS.index(x) for x in editorial_labels])
    out = {}
    for name, run in models.items():
        pred = ev.load_logits(run, "test")[rows].argmax(1)
        lab = [LABELS[i] for i in pred]
        ok = [p in v for p, v in zip(lab, verified_labels) if v]
        out[name] = {"n_section": int(len(pred)), "acc_vs_section": float((pred == y_sec).mean()),
                     "acc_vs_verified": float(np.mean(ok)) if ok else None, "n_verified": len(ok)}
    return out


def audit_model_check() -> dict:
    """{display name: {n_section, acc_vs_section, acc_vs_verified, n_verified}} on the 300 audited articles,
    against the editorial labels and the final verified labels."""
    df = audit_items()
    return model_check(df["doc_id"], df["editorial_label"], df["final_labels"])


# ----------------------------------------------------------------------------- agreement statistics
def kappa(a, b) -> float:
    """Cohen's kappa of two nominal label sequences."""
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    cats = np.union1d(a, b)
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def alpha_nominal(a, b) -> float:
    """Krippendorff's alpha for two coders, nominal data, no missing values."""
    a, b = np.asarray(a), np.asarray(b)
    vals = np.concatenate([a, b])
    n = len(vals)
    _, counts = np.unique(vals, return_counts=True)
    do = (a != b).mean()
    de = 1 - ((counts * (counts - 1)).sum() / (n * (n - 1)))
    return 1 - do / de


def bootstrap_statistic(fn, *cols, rng: np.random.Generator, n_boot: int = N_BOOT) -> list[float]:
    """95% percentile interval of fn(*cols) over n_boot resamples of the rows, drawn from `rng`."""
    n = len(cols[0])
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        vals.append(fn(*[np.asarray(c)[i] for c in cols]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def weighted_rate(df: pd.DataFrame, col: str, pop: dict[str, int], rng: np.random.Generator,
                  strata: str = "source", n_boot: int = N_BOOT) -> tuple[float, list[float]]:
    """Mean of a 0/1 column weighted by the population of each source, with a stratified bootstrap interval."""
    w = {s: pop[s] / sum(pop.values()) for s in pop}
    est = sum(w[s] * df.loc[df[strata] == s, col].mean() for s in pop)
    vals = []
    for _ in range(n_boot):
        parts = []
        for s in pop:
            g = df.loc[df[strata] == s, col].to_numpy()
            parts.append(w[s] * g[rng.integers(0, len(g), len(g))].mean())
        vals.append(sum(parts))
    return float(est), [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


# ----------------------------------------------------------------------------- mapping rules that were not confirmed
def section_rules_of(articles: pd.DataFrame) -> list[set]:
    """For every CC-NEWS test article the set of rule keys (language scope, section name) that produced its label."""
    import json
    import re

    from statickd.testset import iptc_map as im

    out = []
    for sl, lang in zip(articles.original_label, articles.lang):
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


def unconfirmed_mapping_articles(test: pd.DataFrame) -> np.ndarray:
    """Test articles whose label comes from a section rule or a dataset category that the adjudicated labels of the
    blind mapping audit do not confirm (boolean mask over the rows of `test`)."""
    rules, categories = mapping_audit()
    not_mapped = {"dropped", "not_mappable_to_one_topic"}
    differs = lambda t: t["authors_label"] != t["adjudicated_label"]  # noqa: E731
    bad_rules = {(r.language_scope, r.section_name) for r in rules[differs(rules)].itertuples() if r.authors_label not in not_mapped}
    bad_categories = {(s, r.category.strip().lower()) for r in categories[differs(categories)].itertuples()
                      if r.authors_label not in not_mapped for s in r.sources}
    out = np.array([(s, str(label).strip().lower()) in bad_categories for s, label in zip(test["source"], test["original_label"])])
    cc = (test["source"] == "ccnews_jsonld").to_numpy()
    out[np.flatnonzero(cc)] |= np.array([bool(used & bad_rules) for used in section_rules_of(test[cc])])
    return out
