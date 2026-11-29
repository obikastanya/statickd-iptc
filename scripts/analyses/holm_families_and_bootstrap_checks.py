"""Holm families and bootstrap robustness checks, re-analysed from stored test predictions (no training).

Parts of the output (JSON keys):
  families               test families fixed by research question, every test of the study inside a family, Holm
                         over the whole family (no selection by result); unstratified and source-stratified bootstrap,
                         p-values in the (k+1)/(B+1) convention. Families: SIG_main_14 (significance table),
                         SIG_variants_4 (frozen-embedding ensemble, folded linear-head Model2Vec ensemble, MiniLM-L6 and
                         DistilmBERT with 512 tokens), SIG_ablation_14, EQ_model_15, EQ_variants_5, EQ_ablation_14,
                         EQ_all_34 (one family of all equivalence tests)
  macro_f1_definition    macro-F1 definition in the bootstrap: labels present in each resample (paper) against a fixed
                         set of 17 labels with zero_division 0 and 1; frequency of labels missing from a resample
  hierarchical_bootstrap seed + cluster (hierarchical) bootstrap as a sensitivity check for the ablations and the
                         model comparisons
  families_large_b       Monte Carlo stability of the families with B = 20,000 resamples (seed 1)
  mnds_conflicting_labels the MN-DS test articles whose duplicate rows carry different level-1 labels: set-valued
                         scoring and exclusion
  pareto                 exact Pareto frontier (point estimates) separated from the uncertainty-aware comparison

Bootstrap conventions as label_inventory_and_frozen_ensemble.py: paired tests B = 2,000 resamples with seed 0
(reproduce the paper), CIs from the first 1,000. Stratified = clusters resampled within each of the six sources
(stratified_bootstrap_and_label_checks.strat_samples). The environment variables HOLM_CHECKS_OUT, HOLM_CHECKS_B and
HOLM_CHECKS_B_BIG change the output file name and the two numbers of resamples.

Inputs: the released predictions, PAPER_NUMBERS (written by the notebook, so run the notebook first; used by the
Pareto part), and the raw MN-DS release in EXTERNAL_DIR (python -m statickd.testset.external) for
mnds_conflicting_labels, which is skipped when the file is missing. The released manifest has no headline field: the
headline of a test article is the title of the raw MN-DS row with the same URL whose title begins the article text.

Usage (from the project root):
    python scripts/analyses/holm_families_and_bootstrap_checks.py
Output: ANALYSES_DIR/holm_families_and_bootstrap_checks.json.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analyses"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from statickd import evaluation as ev  # noqa: E402
from statickd import experiments as ex  # noqa: E402
from statickd.config import LABELS, NUM_LABELS  # noqa: E402
from statickd.data import softmax  # noqa: E402
from statickd.paths import ANALYSES_DIR, EXTERNAL_DIR, PAPER_NUMBERS  # noqa: E402

from label_inventory_and_frozen_ensemble import KEYS, MAIN, MARGIN, jsonable  # noqa: E402
from stratified_bootstrap_and_label_checks import strat_groups, strat_samples  # noqa: E402

OUT_DIR = ANALYSES_DIR
OUT_JSON = OUT_DIR / os.environ.get("HOLM_CHECKS_OUT", "holm_families_and_bootstrap_checks.json")
B = int(os.environ.get("HOLM_CHECKS_B", 2000))
B_BIG = int(os.environ.get("HOLM_CHECKS_B_BIG", 20000))
N_CI = min(1000, B)
METRICS = ("present", "fixed17_zd0", "fixed17_zd1")

FAMILY14 = [m for m in MAIN if m != "statickd"]
VARIANTS = ["frozen_ens", "m2v_lin_ens", "minilm_kd_len512", "distilmbert_kd_len512"]   # model variants beyond the main table
EXTRA_KEYS = {"frozen_ens": "frozen_ens012", "m2v_lin_ens": "m2v_lin_nonorm_ens012_folded", "statickd_len512": "statickd_len512",
              "minilm_kd_len512": "minilm_kd_t1_len512", "distilmbert_kd_len512": "distilmbert_kd_len512"}
ABL = [c for c in ex.ABLATIONS if c != "full"]


# ----------------------------------------------------------------------------- metrics
def f1_three(yi: np.ndarray, pi: np.ndarray):
    """Macro-F1 over present labels (paper), over all 17 labels with zero_division 0 and with zero_division 1."""
    cm = np.bincount(yi * NUM_LABELS + pi, minlength=NUM_LABELS * NUM_LABELS).reshape(NUM_LABELS, NUM_LABELS)
    tp = np.diag(cm).astype(float)
    sup, prd = cm.sum(1), cm.sum(0)
    den = sup + prd
    f1 = np.divide(2 * tp, den, out=np.zeros(NUM_LABELS), where=den > 0)
    present = f1[sup > 0].mean()
    zd0 = f1.mean()
    zd1 = np.where(den == 0, 1.0, f1).mean()
    return present, zd0, zd1


def p_two(diffs: np.ndarray) -> dict:
    n = len(diffs)
    k = int(min((diffs <= 0).sum(), (diffs >= 0).sum()))
    return {"p_raw": float(min(1.0, 2 * k / n)), "p": float(min(1.0, 2 * (k + 1) / (n + 1))), "k": k}


def tost(diffs: np.ndarray, margin: float = MARGIN) -> dict:
    n = len(diffs)
    k = int(max((diffs <= -margin).sum(), (diffs >= margin).sum()))
    lo, hi = np.percentile(diffs, [5, 95])
    p = (k + 1) / (n + 1)
    return {"ci90": [float(lo), float(hi)], "p_raw": float(k / n), "p": float(p), "k": k,
            "mc_se": float(np.sqrt(p * (1 - p) / n)), "inside_margin": bool(-margin < lo and hi < margin)}


def holm(ps) -> list:
    return [float(x) for x in ev.holm(np.asarray(ps, float))]


# ----------------------------------------------------------------------------- data
def load_all(test: pd.DataFrame):
    n = len(test)

    def chk(a):
        assert len(a) == n, len(a)
        return a

    preds = {}
    for m in FAMILY14 + ["statickd"]:
        preds[m] = chk(ev.pred_view(KEYS.get(m, m), "test"))
    for m, k in EXTRA_KEYS.items():
        preds[m] = chk(ev.pred_view(k, "test"))
    # cascade: theta chosen on dev with the rule of cascade_select_threshold.py
    p_dev = softmax(ev.load_logits("statickd", "dev"))
    y_dev = ev.eval_view("dev").y.to_numpy()
    pt_dev = ev.load_pred("teacher_onnx_int8", "dev")
    f1_t = ev.macro_f1(y_dev, pt_dev)
    grid = {th: ev.macro_f1(y_dev, np.where(p_dev.max(1) >= th, p_dev.argmax(1), pt_dev)) for th in (0.5, 0.6, 0.7, 0.8, 0.9)}
    reach = [th for th, f in grid.items() if f >= f1_t]
    theta = reach[0] if reach else max(grid, key=lambda th: (grid[th], -th))
    ps = softmax(ev.load_logits("statickd", "test"))
    preds["cascade"] = np.where(ps.max(1) >= theta, ps.argmax(1), preds["teacher_onnx_int8"])
    runs = {}
    for c, (_, _, seeds) in ex.ABLATIONS.items():
        for s in seeds:
            runs[ex.run_name(c, s)] = chk(ev.pred_view(ex.run_name(c, s), "test"))
    # 3-seed ensembles of the final recipe (mean of logits = mean of folded tables) for the seed sensitivity
    full_logits = {s: ev.load_logits(ex.run_name("full", s), "test")[test.index.to_numpy()] for s in ex.MAIN_SEEDS}
    combos = list(itertools.combinations(ex.MAIN_SEEDS, 3))
    ens = {f"ens{a}{b}{c}": (full_logits[a] + full_logits[b] + full_logits[c]).argmax(1) for a, b, c in combos}
    return preds, runs, ens, theta


# ----------------------------------------------------------------------------- bootstrap loops
def run_loop(y, arrays: dict, sampler, n_boot: int, metrics=METRICS, track_missing=False):
    vals = {mt: {k: np.empty(n_boot) for k in arrays} for mt in metrics}
    missing = np.zeros((n_boot, NUM_LABELS), bool) if track_missing else None
    idx_mt = [METRICS.index(mt) for mt in metrics]
    for b, idx in enumerate(sampler):
        yi = y[idx]
        if track_missing:
            missing[b] = np.bincount(yi, minlength=NUM_LABELS) == 0
        for k, p in arrays.items():
            r = f1_three(yi, p[idx])
            for mt, j in zip(metrics, idx_mt):
                vals[mt][k][b] = r[j]
    return vals, missing


def unstrat(n, cl, n_boot, seed):
    return ev.bootstrap_samples(n, cl, n_boot, seed)


def strat(src, cl, n_boot, seed):
    groups = strat_groups(src, cl)
    return (np.concatenate(parts) for parts in strat_samples(groups, n_boot, seed))


# ----------------------------------------------------------------------------- tests
def comparison(full: dict, vals: dict, a: list, b: list) -> dict:
    delta = float(np.mean([full[k] for k in a]) - np.mean([full[k] for k in b]))
    diffs = np.mean([vals[k] for k in a], axis=0) - np.mean([vals[k] for k in b], axis=0)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    out = {"delta": delta, "ci95": [float(lo), float(hi)], "two_sided": p_two(diffs), "tost": tost(diffs)}
    return out


def define_tests():
    """Every comparison of the study on the test set, grouped by research question (fixed before computing)."""
    sig_main = {m: (["statickd"], [m]) for m in FAMILY14}
    sig_var = {m: (["statickd"], [m]) for m in VARIANTS}
    abl = {c: ([ex.run_name(c, s) for s in ex.ABLATIONS[c][2]], [ex.run_name("full", s) for s in ex.MAIN_SEEDS]) for c in ABL}
    eq_model = {**{m: (["statickd"], [m]) for m in FAMILY14}, "cascade_vs_teacher_onnx_int8": (["cascade"], ["teacher_onnx_int8"])}
    eq_var = {**{m: (["statickd"], [m]) for m in VARIANTS}, "statickd_len512": (["statickd_len512"], ["statickd"])}
    return sig_main, sig_var, abl, eq_model, eq_var


def families(full, vals) -> dict:
    sig_main, sig_var, abl, eq_model, eq_var = define_tests()
    res = {}
    for name, tests, kind in (("SIG_main_14", sig_main, "two_sided"), ("SIG_variants_4", sig_var, "two_sided"),
                              ("SIG_ablation_14", abl, "two_sided"), ("EQ_model_15", eq_model, "tost"),
                              ("EQ_variants_5", eq_var, "tost"), ("EQ_ablation_14", abl, "tost")):
        rows = {k: comparison(full, vals, a, b) for k, (a, b) in tests.items()}
        ps = [rows[k][kind]["p"] for k in rows]
        ps_raw = [rows[k][kind]["p_raw"] for k in rows]
        for k, h, hr in zip(rows, holm(ps), holm(ps_raw)):
            rows[k][kind]["holm"] = h
            rows[k][kind]["holm_raw"] = hr
        res[name] = {"kind": kind, "m": len(rows), "rows": rows}
    # sensitivity: one family of all 34 equivalence tests
    allrows = {}
    for fam in ("EQ_model_15", "EQ_variants_5", "EQ_ablation_14"):
        for k, v in res[fam]["rows"].items():
            allrows[f"{fam}:{k}"] = v["tost"]["p"]
    for (k, p), h in zip(allrows.items(), holm(list(allrows.values()))):
        allrows[k] = {"p": p, "holm_all34": h}
    res["EQ_all_34"] = allrows
    return res


def summarize_decisions(fam: dict) -> dict:
    """Compact view: tests that pass at 0.05 after Holm."""
    out = {}
    for name, f in fam.items():
        if name == "EQ_all_34":
            out[name] = sorted(k for k, v in f.items() if v["holm_all34"] < 0.05)
            continue
        kind = f["kind"]
        out[name] = sorted(k for k, v in f["rows"].items() if v[kind]["holm"] < 0.05)
    return out


# ----------------------------------------------------------------------------- seed + cluster (hierarchical) bootstrap
def hierarchical(full, vals, ens_full, ens_vals, seed=2) -> dict:
    rng = np.random.default_rng(seed)
    nb = len(next(iter(vals.values())))
    out = {"ablation": {}, "models": {}}
    full_runs = [ex.run_name("full", s) for s in ex.MAIN_SEEDS]
    F = np.stack([vals[k] for k in full_runs])
    for c in ABL:
        runs = [ex.run_name(c, s) for s in ex.ABLATIONS[c][2]]
        V = np.stack([vals[k] for k in runs])
        iv = rng.integers(0, len(runs), (nb, len(runs)))
        jf = rng.integers(0, len(full_runs), (nb, len(full_runs)))
        diffs = V[iv, np.arange(nb)[:, None]].mean(1) - F[jf, np.arange(nb)[:, None]].mean(1)
        delta = float(np.mean([full[k] for k in runs]) - np.mean([full[k] for k in full_runs]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        out["ablation"][c] = {"delta": delta, "ci95": [float(lo), float(hi)], "two_sided": p_two(diffs), "tost": tost(diffs)}
    names = list(ens_vals)
    E = np.stack([ens_vals[k] for k in names])
    pick = rng.integers(0, len(names), nb)
    e = E[pick, np.arange(nb)]
    ens_mean_full = float(np.mean([ens_full[k] for k in names]))
    for m in FAMILY14 + VARIANTS:
        diffs = e - vals[m]
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        out["models"][m] = {"delta_mean_over_120_ensembles": ens_mean_full - full[m], "ci95": [float(lo), float(hi)],
                            "two_sided": p_two(diffs), "tost": tost(diffs)}
    out["ensemble_spread"] = {"n_ensembles": len(names), "min": float(min(ens_full.values())),
                              "max": float(max(ens_full.values())), "mean": ens_mean_full,
                              "sd": float(np.std(list(ens_full.values()), ddof=1))}
    for fam, keys, kind in (("ablation", ABL, "two_sided"), ("models", FAMILY14, "two_sided")):
        ps = [out[fam][k][kind]["p"] for k in keys]
        for k, h in zip(keys, holm(ps)):
            out[fam][k][kind]["holm"] = h
    ps = [out["ablation"][k]["tost"]["p"] for k in ABL]
    for k, h in zip(ABL, holm(ps)):
        out["ablation"][k]["tost"]["holm"] = h
    return out


# ----------------------------------------------------------------------------- MN-DS conflicting labels
MNDS_RAW = EXTERNAL_DIR / "mnds" / "MN-DS-news-classification.csv"


def mnds_headlines(m: pd.DataFrame, raw: pd.DataFrame) -> list[str]:
    """Headline of every MN-DS test article: the stripped title of the raw row with the article's URL whose title
    begins the article text (the test-set builder writes headline + body; whitespace is compared collapsed)."""
    titles = raw.assign(t=raw["title"].fillna("").str.strip()).groupby("url")["t"].agg(lambda s: sorted(set(s)))
    out = []
    for url, text in zip(m.url, m.text):
        norm = " ".join(text.split())
        match = [t for t in titles.get(url, []) if norm.startswith(" ".join(t.split()))]
        assert len(match) == 1, (url, match)
        out.append(match[0])
    return out


def mnds_conflicts(test: pd.DataFrame) -> pd.DataFrame:
    raw = pd.read_csv(MNDS_RAW)
    raw["lab"] = raw["category_level_1"].str.strip().str.lower().replace({"religion and belief": "religion"})
    by_url = raw.groupby("url")["lab"].agg(lambda s: sorted(set(s)))
    by_title = raw.groupby("title")["lab"].agg(lambda s: sorted(set(s)))
    m = test[test.source == "mnds"]
    m = m.assign(headline=mnds_headlines(m, raw))
    rows = []
    for i, r in m.iterrows():
        labs = sorted(set(by_url.get(r.url, [])) | set(by_title.get(r.headline, [])))
        if len(labs) > 1:
            rows.append({"pos": test.index.get_loc(i), "doc_id": r.doc_id, "label": r.label, "labels": labs,
                         "by_title": len(by_title.get(r.headline, [])) > 1, "by_url": len(by_url.get(r.url, [])) > 1})
    return pd.DataFrame(rows)


def mnds_conflicting_labels(test, y, cl, preds) -> dict:
    conf = mnds_conflicts(test)
    pos = conf.pos.to_numpy()
    label_id = {l: i for i, l in enumerate(LABELS)}
    sets = [{label_id[l] for l in labs} for labs in conf["labels"]]
    keep = np.ones(len(y), bool)
    keep[pos] = False
    models = ["teacher", "statickd", "minilm_kd", "distilmbert_kd", "model2vec_clf", "ft_kd_subword_q", "tfidf_svm_kd"]
    ys = {}
    for m in models:
        yy = y.copy()
        for j, s in zip(pos, sets):
            if preds[m][j] in s:
                yy[j] = preds[m][j]
        ys[m] = yy
    scores = {m: {"original": ev.macro_f1(y, preds[m]), "set_valued": ev.macro_f1(ys[m], preds[m]),
                  "excluded": ev.macro_f1(y[keep], preds[m][keep])} for m in models}
    # paired tests StaticKD vs each model under the three references (site-cluster bootstrap, B = 2,000, seed 0)
    out_tests = {}
    for variant in ("original", "set_valued", "excluded"):
        if variant == "excluded":
            yv, cv, pv = y[keep], cl[keep], {m: preds[m][keep] for m in models}
            yref = {m: yv for m in models}
        else:
            yv, cv, pv = y, cl, {m: preds[m] for m in models}
            yref = {m: (ys[m] if variant == "set_valued" else y) for m in models}
        vals = {m: np.empty(B) for m in models}
        for b, idx in enumerate(ev.bootstrap_samples(len(yv), cv, B, 0)):
            for m in models:
                vals[m][b] = ev.macro_f1(yref[m][idx], pv[m][idx])
        rows = {}
        for m in models:
            if m == "statickd":
                continue
            d = vals["statickd"] - vals[m]
            full_d = ev.macro_f1(yref["statickd"], pv["statickd"]) - ev.macro_f1(yref[m], pv[m])
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows[m] = {"delta": float(full_d), "ci95": [float(lo), float(hi)], "two_sided": p_two(d), "tost": tost(d)}
        out_tests[variant] = rows
    return {"n_conflicting": int(len(conf)), "n_by_title": int(conf.by_title.sum()), "n_by_url": int(conf.by_url.sum()),
            "articles": conf.drop(columns="pos").to_dict("records"),
            "statickd_correct_in_set": int(sum(preds["statickd"][j] in s for j, s in zip(pos, sets))),
            "statickd_correct_stored": int(sum(preds["statickd"][j] == y[j] for j in pos)),
            "scores": scores, "tests": out_tests}


# ----------------------------------------------------------------------------- Pareto frontier
def pareto(full_present: dict) -> dict:
    n = json.load(open(PAPER_NUMBERS, encoding="utf8"))
    models = ["teacher", "teacher_onnx_int8", "distilmbert_kd", "minilm_kd", "statickd", "statickd_compact",
              "ft_kd_subword_q", "ft_kd_subword", "tfidf_svm_kd", "model2vec_clf", "sdstyle_small", "sdstyle_large"]
    rows = {m: {"f1": full_present[m], "tput": n[f"eff.{m}.docs_per_sec_1c"], "ram": n[f"eff.{m}.ram"],
                "size": n[f"eff.{m}.size"], "tput_range": n.get(f"eff.{m}.dps_1c.range")} for m in models}

    def frontier(objs):
        """objs: list of (key, sign) with sign +1 = larger is better."""
        front = []
        for a in models:
            dominated_by = []
            for b in models:
                if a == b:
                    continue
                ge = all(s * rows[b][o] >= s * rows[a][o] for o, s in objs)
                gt = any(s * rows[b][o] > s * rows[a][o] for o, s in objs)
                if ge and gt:
                    dominated_by.append(b)
            if not dominated_by:
                front.append(a)
            rows[a].setdefault("dominated_by", {})[",".join(o for o, _ in objs)] = dominated_by
        return front

    out = {"rows": rows,
           "front_f1_tput": frontier([("f1", 1), ("tput", 1)]),
           "front_f1_tput_ram": frontier([("f1", 1), ("tput", 1), ("ram", -1)]),
           "front_f1_tput_size": frontier([("f1", 1), ("tput", 1), ("size", -1)]),
           "front_f1_tput_ram_size": frontier([("f1", 1), ("tput", 1), ("ram", -1), ("size", -1)])}
    return out


# ----------------------------------------------------------------------------- main
def main() -> None:
    t_all = time.time()
    test = ev.eval_view("test")
    y, src, cl = test.y.to_numpy(), test.source.to_numpy(), test.cluster.to_numpy()
    preds, runs, ens, theta = load_all(test)
    arrays = {**preds, **runs}
    full = {mt: {} for mt in METRICS}
    for k, p in {**arrays, **ens}.items():
        r = f1_three(y, p)
        for j, mt in enumerate(METRICS):
            full[mt][k] = float(r[j])
    res = {"theta": theta, "B": B, "B_big": B_BIG, "n": len(y)}
    print(f"loaded {len(arrays)} arrays + {len(ens)} ensembles in {time.time() - t_all:.0f}s", flush=True)

    # --- main loops (B = 2,000, seed 0): reproduce paper, three metric definitions
    t0 = time.time()
    vu, miss_u = run_loop(y, {**arrays, **ens}, unstrat(len(y), cl, B, 0), B, track_missing=True)
    print(f"unstratified B={B}: {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    vs, miss_s = run_loop(y, arrays, strat(src, cl, B, 0), B, track_missing=True)
    print(f"stratified B={B}: {time.time() - t0:.0f}s", flush=True)

    res["families"] = {}
    for cond, vals in (("unstratified", vu), ("stratified", vs)):
        res["families"][cond] = {}
        for mt in METRICS:
            fam = families(full[mt], vals[mt])
            res["families"][cond][mt] = {"families": fam, "passing_after_holm": summarize_decisions(fam)}

    # --- macro-F1 definition: missing labels and CIs under the three definitions
    definition = {}
    for cond, miss in (("unstratified", miss_u), ("stratified", miss_s)):
        definition[cond] = {"share_draws_with_missing_label": float(miss.any(1).mean()),
                            "mean_missing_labels_per_draw": float(miss.sum(1).mean()),
                            "max_missing_labels": int(miss.sum(1).max()),
                            "per_label_share_missing": {LABELS[j]: float(miss[:, j].mean()) for j in range(NUM_LABELS)}}
    cis = {}
    for m in ["teacher", "statickd", "minilm_kd", "distilmbert_kd", "model2vec_clf", "ft_kd_subword_q", "tfidf_svm_kd",
              "frozen_ens", "m2v_lin_ens"]:
        cis[m] = {mt: {"full": full[mt][m], "ci95_unstrat": [float(x) for x in np.percentile(vu[mt][m][:N_CI], [2.5, 97.5])],
                       "ci95_strat": [float(x) for x in np.percentile(vs[mt][m][:N_CI], [2.5, 97.5])]} for mt in METRICS}
    definition["cis"] = cis
    res["macro_f1_definition"] = definition

    # --- seed + cluster (hierarchical) bootstrap (unstratified draws, present labels)
    res["hierarchical_bootstrap"] = hierarchical(full["present"], vu["present"], {k: full["present"][k] for k in ens},
                              {k: vu["present"][k] for k in ens})

    # --- Monte Carlo stability: B = 20,000, seed 1, present labels
    t0 = time.time()
    vub, _ = run_loop(y, arrays, unstrat(len(y), cl, B_BIG, 1), B_BIG, metrics=("present",))
    print(f"unstratified B={B_BIG}: {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    vsb, _ = run_loop(y, arrays, strat(src, cl, B_BIG, 1), B_BIG, metrics=("present",))
    print(f"stratified B={B_BIG}: {time.time() - t0:.0f}s", flush=True)
    res["families_large_b"] = {}
    for cond, vals in (("unstratified", vub), ("stratified", vsb)):
        fam = families(full["present"], vals["present"])
        res["families_large_b"][cond] = {"families": fam, "passing_after_holm": summarize_decisions(fam)}

    # --- MN-DS conflicting labels (needs the raw MN-DS release)
    t0 = time.time()
    res["mnds_conflicting_labels"] = mnds_conflicting_labels(test, y, cl, preds) if MNDS_RAW.exists() else None
    print(f"MN-DS conflicting labels: {time.time() - t0:.0f}s" if MNDS_RAW.exists()
          else "MN-DS conflicting labels skipped: raw MN-DS file not in EXTERNAL_DIR", flush=True)

    # --- Pareto frontier
    res["pareto"] = pareto(full["present"])
    res["total_s"] = round(time.time() - t_all, 1)
    OUT_JSON.write_text(json.dumps(jsonable(res), indent=1, ensure_ascii=False), encoding="utf8")
    print("written", OUT_JSON, f"in {res['total_s']}s", flush=True)


if __name__ == "__main__":
    main()
