"""Statistical tests of the paper on stored predictions, shared by the scripts in scripts/analyses/.

* Uncertainty: site-cluster bootstrap. Whole news sites are drawn with replacement on the test and the held-out set. The
  development set has one source without site information, so single articles are drawn there.
* Difference between two models: all models are scored on the same 2,000 resamples (seed 0). The two-sided p-value is
  2 (k + 1) / (B + 1), where k counts the resamples in which the difference is zero or has the opposite sign.
* Equivalence: two one-sided tests (TOST) with a margin of 0.01 macro-F1. Two models are equivalent if the 90% interval
  of their difference lies within the margin. The p-value is (k + 1) / (B + 1) of the larger tail.
* Multiple tests: Holm correction within each family of tests.
* Source-stratified bootstrap: sites are drawn within each of the six sources, so every resample keeps the mix of
  sources. Sources without web addresses are resampled by article.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from statickd import evaluation as ev
from statickd.config import LABELS, NUM_LABELS
from statickd.paths import ANALYSES_DIR

B = 2000              # resamples of the paired tests
N_CI = 1000           # resamples of the 95% intervals of single models and of the model comparisons
MARGIN = 0.01         # equivalence margin in macro-F1
INDIAN_LANGUAGES = ("bn", "ml", "or", "pa")     # Bangla, Malayalam, Odia, Punjabi

STATICKD, STAGE1, TEACHER, TEACHER_8BIT = "statickd", "stage1", "teacher_xlmr_large", "teacher_xlmr_large_onnx_int8"
# the 16 compared models in the row order of the paper: run -> name
BASELINES = {
    TEACHER: "Teacher XLM-R-large",
    TEACHER_8BIT: "Teacher XLM-R-large, 8-bit",
    "minilm_l6_kd_512_tokens": "MiniLM-L6 + KD, 512 tokens",
    "minilm_l6_kd": "MiniLM-L6 + KD",
    "distilmbert_kd_512_tokens": "DistilmBERT + KD, 512 tokens",
    "distilmbert_kd": "DistilmBERT + KD",
    "model2vec_classifier_kd": "Model2Vec classifier + KD",
    "model2vec_linear_head_folded_ensemble": "Model2Vec linear + KD, folded",
    "tfidf_svm_kd": "TF-IDF + SVM + KD",
    "fasttext_kd_subword": "fastText + KD, subword",
    "fasttext_kd_word": "fastText + KD, word",
    "fasttext_kd_subword_quantized": "fastText + KD, quantized",
    "sdstyle_kd_0_13b_seed0": "SD-style + KD, 0.13B",
    "sdstyle_kd_0_27b_seed0": "SD-style + KD, 0.27B",
    "fasttext_gpt4o_subword": "fastText, GPT-4o labels, subword",
    "fasttext_gpt4o_word": "fastText, GPT-4o labels, word",
}
NAMES = {**BASELINES, STATICKD: "StaticKD", STAGE1: "Stage 1 alone"}


# ----------------------------------------------------------------------------- metrics
def accuracy(y, p) -> float:
    return float((np.asarray(y) == np.asarray(p)).mean())


METRIC = {"dev": ev.macro_f1, "test": ev.macro_f1, "heldout": accuracy}     # held-out: agreement with the teacher


def reference(set_name: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Reference labels and bootstrap clusters of an evaluation set (None = resample articles)."""
    view = ev.eval_view(set_name)
    return view["y"].to_numpy(), None if set_name == "dev" else view["cluster"].to_numpy()


def score(run: str, set_name: str = "test") -> float:
    return METRIC[set_name](reference(set_name)[0], ev.pred_view(run, set_name))


def indian_accuracy(run: str) -> float:
    """Test accuracy over all articles in the four Indian languages."""
    view = ev.eval_view("test")
    m = view["lang"].isin(INDIAN_LANGUAGES).to_numpy()
    return accuracy(view["y"].to_numpy()[m], ev.pred_view(run, "test")[m])


# ----------------------------------------------------------------------------- p-values and intervals
def interval(values, level: float = 95) -> list[float]:
    tail = (100 - level) / 2
    return [float(v) for v in np.percentile(values, [tail, 100 - tail])]


def p_two_sided(diffs) -> float:
    d = np.asarray(diffs)
    return float(min(1.0, 2 * (int(min((d <= 0).sum(), (d >= 0).sum())) + 1) / (len(d) + 1)))


def p_equivalence(diffs, margin: float = MARGIN) -> float:
    d = np.asarray(diffs)
    return float((int(max((d <= -margin).sum(), (d >= margin).sum())) + 1) / (len(d) + 1))


def compare(diffs, delta: float, n_ci: int = B) -> dict:
    """Difference, 95% and 90% intervals, two-sided p-value, and TOST p-value from the resampled differences."""
    ci90 = interval(diffs, 90)
    return {"delta": float(delta), "ci95": interval(np.asarray(diffs)[:n_ci]), "p": p_two_sided(diffs), "ci90": ci90,
            "tost_p": p_equivalence(diffs), "equivalent": bool(-MARGIN < ci90[0] and ci90[1] < MARGIN)}


def add_holm(rows: dict, tests=("p", "tost_p")) -> dict:
    """Holm-adjusted p-values over all rows of a family, added as <test>_holm."""
    keys = list(rows)
    for t in tests:
        for k, h in zip(keys, ev.holm([rows[k][t] for k in keys])):
            rows[k][f"{t}_holm"] = float(h)
    return rows


# ----------------------------------------------------------------------------- resampling
def resampled(predictions: dict[str, np.ndarray], y: np.ndarray, clusters=None, metric=ev.macro_f1, n_boot: int = B,
              seed: int = 0, samples=None) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Score of every prediction on all articles and on the same bootstrap resamples."""
    values = {k: np.empty(n_boot) for k in predictions}
    for b, i in enumerate(samples or ev.bootstrap_samples(len(y), clusters, n_boot, seed)):
        for k, p in predictions.items():
            values[k][b] = metric(y[i], p[i])
    return {k: metric(y, p) for k, p in predictions.items()}, values


def resampled_runs(runs, set_name: str = "test", **options):
    y, clusters = reference(set_name)
    return resampled({r: ev.pred_view(r, set_name) for r in runs}, y, clusters, METRIC[set_name], **options)


def source_groups(sources: np.ndarray, clusters: np.ndarray) -> list:
    """Per source: ("clusters", index arrays of its sites) or ("articles", its article indices)."""
    groups = []
    for s in sorted(np.unique(sources)):
        idx = np.flatnonzero(sources == s)
        if len(np.unique(clusters[idx])) > 1:
            groups.append(("clusters", [idx[g] for g in ev._cluster_index(clusters[idx])]))
        else:
            groups.append(("articles", idx))
    return groups


def stratified_samples(sources, clusters, n_boot: int = B, seed: int = 0):
    """Source-stratified resamples, each as a list with one index array per source."""
    groups = source_groups(np.asarray(sources), np.asarray(clusters))
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        parts = []
        for kind, g in groups:
            if kind == "clusters":
                parts.append(np.concatenate([g[k] for k in rng.integers(0, len(g), len(g))]))
            else:
                parts.append(g[rng.integers(0, len(g), len(g))])
        yield parts


# ----------------------------------------------------------------------------- label checks
def checked_label_sets() -> dict:
    """The audited and the double-annotated articles: name -> (test rows, correct[article, topic])."""
    from statickd import annotations as ann
    test = ev.eval_set("test")
    position = pd.Series(np.arange(len(test)), index=test["doc_id"].astype(str))
    one = lambda labels: np.eye(NUM_LABELS, dtype=bool)[[LABELS.index(v) for v in labels]]  # noqa: E731
    audit, blind = ann.audit_items(), ann.blind_double_labels()
    ra, rb = position.loc[audit["doc_id"]].to_numpy(), position.loc[blind["doc_id"]].to_numpy()
    return {"audit_editorial": (ra, one(audit["editorial_label"])),
            "audit_checked": (ra, np.array([[label in v for label in LABELS] for v in audit["final_labels"]])),
            "double_annotation_editorial": (rb, one(blind["editorial_label"])),
            "double_annotation_human": (rb, one(blind["adjudicated_main_topic"]))}


# ----------------------------------------------------------------------------- output
def stars(row: dict, key: str = "p_holm") -> str:
    return "*" if row[key] < 0.05 else ""


def text(row: dict, digits: int = 3) -> str:
    """'+0.015 [+0.001, +0.023]'"""
    lo, hi = row["ci95"]
    return f"{row['delta']:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def publish(name: str, result: dict, tables: dict[str, pd.DataFrame] | None = None) -> Path:
    """Write results/analyses/<name>.json, one CSV per table, and print the tables."""
    ANALYSES_DIR.mkdir(parents=True, exist_ok=True)
    out = ANALYSES_DIR / f"{name}.json"
    out.write_text(json.dumps(result, indent=1, default=float, ensure_ascii=False), encoding="utf8")
    for title, table in (tables or {}).items():
        table.to_csv(ANALYSES_DIR / f"{name}__{title}.csv", encoding="utf8")
        print(f"\n== {title}\n{table.to_string()}", flush=True)
    print(f"\nwrote {out.name} to results/analyses", flush=True)
    return out


def load_result(name: str) -> dict:
    """Result of an analysis script that ran before."""
    path = ANALYSES_DIR / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"run scripts/analyses/{name}.py first ({path.name} is missing)")
    return json.loads(path.read_text(encoding="utf8"))
