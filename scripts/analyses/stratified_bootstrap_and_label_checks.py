"""Source-stratified bootstrap and label checks, re-analysed from stored predictions (no training).

Parts of the output (JSON keys; each can be run alone by passing its key on the command line):
  stratified_bootstrap   source-stratified site-cluster bootstrap (CIs, paired tests with Holm, TOST of the eleven
                         equivalence claims), mean of per-source macro-F1 and restricted-inventory macro-F1
  ece                    ECE with bootstrap CIs (StaticKD, teacher; dev and test) and the paired difference
  label_noise            audited labels of the 300 audit articles: accuracies, gains, paired differences
  statickd_len512        StaticKD with input truncated to 512 tokens
  teacher_confidence     teacher entropy / max probability on the distillation data
  per_label_thresholds   per-label precision/recall/F1 and confidence-threshold filtering
  operating_regime       operating regime from the stored CPU benchmark
  manifest_fields        fields of the released test-set manifest (and of the locally built test set, if present)

Bootstrap conventions as label_inventory_and_frozen_ensemble.py (N_BOOT = 1000): CIs = first 1,000 resamples, paired
tests 2,000 resamples, seed 0. Unstratified = the paper's site-cluster bootstrap (ev.bootstrap_samples). Stratified = clusters
are resampled with replacement WITHIN each of the six test sources (the six sources and their sizes in clusters stay
fixed); a source that has only one cluster (no site information: l3cube_indic, bangla_plos, indonews) is resampled
by documents within the source.

Inputs: the released data record (predictions, test manifest, distillation data, audit annotations via
statickd.annotations), the released StaticKD model (statickd_len512 runs it with 512 tokens), the CPU measurements
shipped in MEASUREMENTS_DIR, label_inventory_and_frozen_ensemble.json (run that script first), and PAPER_NUMBERS
(written by the notebook, so run the notebook first).

Usage (from the project root):
    python scripts/analyses/stratified_bootstrap_and_label_checks.py [part ...]
Output: ANALYSES_DIR/stratified_bootstrap_and_label_checks.json and
        ANALYSES_DIR/statickd_len512_predictions/statickd_len512__<set>.npz.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analyses"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from statickd import analysis as an  # noqa: E402
from statickd import evaluation as ev  # noqa: E402
from statickd import experiments as ex  # noqa: E402
from statickd.config import LABELS, NUM_LABELS  # noqa: E402
from statickd.data import load_distillation_pool, softmax  # noqa: E402
from statickd.paths import (ANALYSES_DIR, CPU_BENCHMARK, FINAL_MODELS_DIR, MEASUREMENTS_DIR, PAPER_NUMBERS,  # noqa: E402
                            TEST_MANIFEST, TESTSET_DIR, UNIFIED_TEST_PATH, released_or_local)

from label_inventory_and_frozen_ensemble import (KEYS, MAIN, N_BOOT, N_PAIRED, MARGIN, acc, ci_from,  # noqa: E402
                                                 jsonable, paired_from, restricted_logits)

OUT_DIR = ANALYSES_DIR
OUT_JSON = OUT_DIR / "stratified_bootstrap_and_label_checks.json"
INVENTORY_JSON = OUT_DIR / "label_inventory_and_frozen_ensemble.json"
LEN512_DIR = OUT_DIR / "statickd_len512_predictions"
FAMILY14 = [m for m in MAIN if m != "statickd"]          # family of the paper's significance table (Holm over 14)
EXTRA = {"minilm_kd_len512": "minilm_kd_t1_len512", "distilmbert_kd_len512": "distilmbert_kd_len512",
         "frozen_ens": "frozen_ens012"}                    # other rows of the main table
DISPLAY = {m: an.MODELS[m][0] for m in an.MODELS}
DISPLAY.update({"minilm_kd_len512": "MiniLM-L6 + KD, 512 tokens", "distilmbert_kd_len512": "DistilmBERT + KD, 512 tokens",
                "frozen_ens": "StaticKD, frozen embeddings (3-seed ens.)", "cascade": "Cascade (theta 0.8)"})


def key(m: str) -> str:
    return KEYS.get(m, m)


def test_logits(m: str) -> np.ndarray:
    return ev.load_logits(EXTRA.get(m) or key(m), "test")


# ----------------------------------------------------------------------------- stratified sampler
def strat_groups(src: np.ndarray, clusters: np.ndarray) -> list:
    out = []
    for s in sorted(np.unique(src)):
        idx = np.flatnonzero(src == s)
        cl = clusters[idx]
        if len(np.unique(cl)) > 1:
            out.append((s, "clusters", [idx[g] for g in ev._cluster_index(cl)]))
        else:
            out.append((s, "documents", idx))
    return out


def strat_samples(groups, n_boot: int = N_PAIRED, seed: int = 0):
    """Yield a list of per-source index arrays per resample (sources fixed, clusters resampled within source)."""
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        parts = []
        for _, kind, g in groups:
            if kind == "clusters":
                pick = rng.integers(0, len(g), len(g))
                parts.append(np.concatenate([g[k] for k in pick]))
            else:
                parts.append(g[rng.integers(0, len(g), len(g))])
        yield parts


def p_two(diffs) -> float:
    return float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))


# ============================================================================ stratified bootstrap
def stratified_bootstrap(test: pd.DataFrame, numbers: dict, inventory: dict) -> dict:
    y, src, cl = test.y.to_numpy(), test.source.to_numpy(), test.cluster.to_numpy()
    sources = sorted(np.unique(src))
    rows = list(MAIN) + list(EXTRA)
    L = {m: test_logits(m) for m in rows}
    # restricted-inventory mask (gold labels per source, as label_inventory_and_frozen_ensemble.label_inventory)
    mask = np.zeros((len(test), NUM_LABELS), bool)
    for s in sources:
        mask[np.ix_(src == s, np.unique(y[src == s]))] = True
    pu = {m: L[m].argmax(1) for m in rows}
    pr = {m: restricted_logits(L[m], mask).argmax(1) for m in rows}
    # eleven equivalence claims (family A of label_inventory_and_frozen_ensemble.tost_holm): cascade theta from dev,
    # ablation seed runs
    p_dev = softmax(ev.load_logits("statickd", "dev"))
    y_dev = ev.eval_view("dev").y.to_numpy()
    pt_dev = ev.load_pred("teacher_onnx_int8", "dev")
    f1_t_dev = ev.macro_f1(y_dev, pt_dev)
    grid = {th: ev.macro_f1(y_dev, np.where(p_dev.max(1) >= th, p_dev.argmax(1), pt_dev)) for th in (0.5, 0.6, 0.7, 0.8, 0.9)}
    reach = [th for th, f in grid.items() if f >= f1_t_dev]
    theta = reach[0] if reach else max(grid, key=lambda th: (grid[th], -th))
    ps = softmax(ev.load_logits("statickd", "test"))
    cascade = np.where(ps.max(1) >= theta, ps.argmax(1), pu["teacher_onnx_int8"])
    claims = inventory["tost_holm"]["families"]["claimed_equivalences"]
    abl_codes = [k.removeprefix("ablation_") for k in claims if k.startswith("ablation_")]
    runs = {}
    for c in ["full", *abl_codes]:
        for s in ex.ABLATIONS[c][2]:
            runs[ex.run_name(c, s)] = ev.load_pred(ex.run_name(c, s), "test")

    pooled = {**{("u", m): pu[m] for m in rows}, **{("r", m): pr[m] for m in rows}, ("u", "cascade"): cascade,
              **{("run", k): v for k, v in runs.items()}}
    full_val = {k: ev.macro_f1(y, p) for k, p in pooled.items()}
    per_src_full = {m: {s: ev.macro_f1(y[src == s], pu[m][src == s]) for s in sources} for m in rows}
    for m in rows:
        full_val[("mps", m)] = float(np.mean(list(per_src_full[m].values())))

    res = {}
    groups = strat_groups(src, cl)
    res["strata"] = {s: {"kind": k, "n_units": len(g), "n": int((src == s).sum())} for s, k, g in groups}
    for cond in ("unstratified", "stratified"):
        t0 = time.time()
        vals = {k: np.empty(N_PAIRED) for k in pooled}
        if cond == "stratified":
            for m in rows:
                vals[("mps", m)] = np.empty(N_PAIRED)
            it = strat_samples(groups)
        else:
            it = ([i] for i in ev.bootstrap_samples(len(y), cl, N_PAIRED, 0))
        for b, parts in enumerate(it):
            i = np.concatenate(parts) if len(parts) > 1 else parts[0]
            yi = y[i]
            for k, p in pooled.items():
                vals[k][b] = ev.macro_f1(yi, p[i])
            if cond == "stratified":
                ys = [y[q] for q in parts]
                for m in rows:
                    vals[("mps", m)][b] = np.mean([ev.macro_f1(yq, pu[m][q]) for yq, q in zip(ys, parts)])
        print(f"[stratified bootstrap] {cond} bootstrap {time.time() - t0:.0f}s", flush=True)

        out = {"ci_macro_f1": {}, "ci_macro_f1_restricted": {}}
        for m in rows:
            out["ci_macro_f1"][m] = {"macro_f1": full_val[("u", m)], "ci95": ci_from(vals[("u", m)])}
            out["ci_macro_f1_restricted"][m] = {"macro_f1": full_val[("r", m)], "ci95": ci_from(vals[("r", m)])}
        # (b) paired, StaticKD - model
        for tag, kind in (("paired", "u"), ("paired_restricted", "r")):
            block = {m: paired_from([full_val[(kind, "statickd")]], [full_val[(kind, m)]], [vals[(kind, "statickd")]], [vals[(kind, m)]])
                     for m in FAMILY14}
            for b_, ph in zip(block.values(), ev.holm([b_["p"] for b_ in block.values()])):
                b_["p_holm14"] = float(ph)
            extra = {m: paired_from([full_val[(kind, "statickd")]], [full_val[(kind, m)]], [vals[(kind, "statickd")]], [vals[(kind, m)]])
                     for m in EXTRA}
            h2 = ev.holm([extra["minilm_kd_len512"]["p"], extra["distilmbert_kd_len512"]["p"]])
            extra["minilm_kd_len512"]["p_holm2"], extra["distilmbert_kd_len512"]["p_holm2"] = float(h2[0]), float(h2[1])
            out[tag] = {"family14": block, "extra": extra}
        # (c) TOST of the eleven equivalence claims
        full_runs = [ex.run_name("full", s) for s in ex.MAIN_SEEDS]
        tests = {}
        for k in claims:
            if k == "model2vec_clf_vs_statickd":
                a, b_ = [("u", "statickd")], [("u", "model2vec_clf")]
            elif k.startswith("cascade"):
                a, b_ = [("u", "cascade")], [("u", "teacher_onnx_int8")]
            else:
                c = k.removeprefix("ablation_")
                a, b_ = [("run", ex.run_name(c, s)) for s in ex.ABLATIONS[c][2]], [("run", r_) for r_ in full_runs]
            tests[k] = paired_from([full_val[x] for x in a], [full_val[x] for x in b_], [vals[x] for x in a], [vals[x] for x in b_])
        names = list(tests)
        raw = [tests[k]["tost_p"] for k in names]
        cons = [(tests[k]["tost_tail_count"] + 1) / (N_PAIRED + 1) for k in names]
        for k, h, hc, c_ in zip(names, ev.holm(raw), ev.holm(cons), cons):
            tests[k].update({"tost_p_conservative": c_, "tost_holm11": float(h), "tost_holm11_conservative": float(hc),
                             "survives_holm": bool(h < 0.05), "survives_holm_conservative": bool(hc < 0.05)})
        out["tost_eleven"] = tests
        if cond == "stratified":
            # mean of per-source macro-F1
            mps = {}
            for m in rows:
                mps[m] = {"per_source": per_src_full[m], "mean_per_source": full_val[("mps", m)], "ci95": ci_from(vals[("mps", m)])}
            blk = {m: paired_from([full_val[("mps", "statickd")]], [full_val[("mps", m)]], [vals[("mps", "statickd")]], [vals[("mps", m)]])
                   for m in FAMILY14}
            for b_, ph in zip(blk.values(), ev.holm([b_["p"] for b_ in blk.values()])):
                b_["p_holm14"] = float(ph)
            ext = {m: paired_from([full_val[("mps", "statickd")]], [full_val[("mps", m)]], [vals[("mps", "statickd")]], [vals[("mps", m)]])
                   for m in EXTRA}
            out["mean_per_source"] = {"scores": mps, "paired_family14": blk, "paired_extra": ext}
        res[cond] = out
    res["theta_dev"] = theta

    # conclusion changes stratified vs unstratified (Holm 0.05 / sign / TOST)
    changes = []
    for tag in ("paired", "paired_restricted"):
        for m in FAMILY14:
            u, s = res["unstratified"][tag]["family14"][m], res["stratified"][tag]["family14"][m]
            if (u["p_holm14"] < 0.05) != (s["p_holm14"] < 0.05):
                changes.append({"test": f"{tag} StaticKD vs {m}", "unstratified_p_holm": u["p_holm14"], "stratified_p_holm": s["p_holm14"],
                                "delta": u["delta"]})
        for m in EXTRA:
            u, s = res["unstratified"][tag]["extra"][m], res["stratified"][tag]["extra"][m]
            pk = "p_holm2" if "p_holm2" in u else "p"
            if (u[pk] < 0.05) != (s[pk] < 0.05):
                changes.append({"test": f"{tag} StaticKD vs {m} ({pk})", "unstratified_p": u[pk], "stratified_p": s[pk], "delta": u["delta"]})
    for k in claims:
        u, s = res["unstratified"]["tost_eleven"][k], res["stratified"]["tost_eleven"][k]
        for f in ("tost_equivalent", "survives_holm"):
            if u[f] != s[f]:
                changes.append({"test": f"TOST {k} ({f})", "unstratified": [u["tost_p"], u["tost_holm11"], u[f]],
                                "stratified": [s["tost_p"], s["tost_holm11"], s[f]]})
    res["conclusion_changes"] = changes
    # sanity: unstratified must reproduce label_inventory_and_frozen_ensemble.json and the paper
    ru = res["unstratified"]["paired"]["family14"]
    res["sanity_vs_label_inventory"] = {
        "m2v_delta_ci": [ru["model2vec_clf"]["delta"], ru["model2vec_clf"]["ci95"]],
        "label_inventory_m2v_delta_ci": [inventory["label_inventory"]["c_statickd_minus"]["unrestricted"]["model2vec_clf"]["delta"],
                                         inventory["label_inventory"]["c_statickd_minus"]["unrestricted"]["model2vec_clf"]["ci95"]],
        "minilm_p_holm": ru["minilm_kd"]["p_holm14"], "paper_minilm_p": numbers.get("sig.test.minilm_kd.p"),
        "teacher_ci": res["unstratified"]["ci_macro_f1"]["teacher"]["ci95"], "paper_teacher_ci": numbers.get("teacher.test.ci"),
        "tost_m2v_p": res["unstratified"]["tost_eleven"]["model2vec_clf_vs_statickd"]["tost_p"],
        "label_inventory_tost_m2v_p": inventory["tost_holm"]["tests"]["model2vec_clf_vs_statickd"]["tost_p"]}
    return res


# ============================================================================ ECE
def ece(test: pd.DataFrame) -> dict:
    out = {}
    for s in ("dev", "test"):
        view = ev.eval_view(s)
        y = view.y.to_numpy()
        P = {m: softmax(ev.logits_view(m, s)) for m in ("statickd", "teacher")}
        full = {m: ev.ece(P[m], y) for m in P}
        conds = [("document", None)] if s == "dev" else [("site-cluster", "u"), ("stratified", "s")]
        for cname, c in conds:
            if c is None:
                it = ev.bootstrap_samples(len(y), None, N_PAIRED, 0)
            elif c == "u":
                it = ev.bootstrap_samples(len(y), view.cluster.to_numpy(), N_PAIRED, 0)
            else:
                it = (np.concatenate(p) for p in strat_samples(strat_groups(view.source.to_numpy(), view.cluster.to_numpy())))
            vals = {m: np.empty(N_PAIRED) for m in P}
            for b, i in enumerate(it):
                for m in P:
                    vals[m][b] = ev.ece(P[m][i], y[i])
            d = vals["statickd"] - vals["teacher"]
            out[f"{s}_{cname}"] = {
                "statickd": {"ece": full["statickd"], "ci95": ci_from(vals["statickd"])},
                "teacher": {"ece": full["teacher"], "ci95": ci_from(vals["teacher"])},
                "diff_statickd_minus_teacher": {"delta": full["statickd"] - full["teacher"],
                                                "ci95": [float(v) for v in np.percentile(d, [2.5, 97.5])], "p": p_two(d)}}
            print(f"[ECE] {s} {cname}", {m: round(full[m], 4) for m in full}, flush=True)
    out["definition"] = "ev.ece: top-1 confidence, 15 equal-width bins (Guo et al., 2017), as for the ece.* numbers of the paper"
    return out


# ============================================================================ label noise
AUDIT_MODELS = {"teacher": "teacher", "StaticKD (final)": "statickd", "Model2Vec classifier + KD": "model2vec_clf",
                "MiniLM-L6 + KD": "minilm_kd_t1", "DistilmBERT + KD": "distilmbert_kd",
                "TF-IDF + SVM + KD": "tfidf_svm_kd", "fastText + KD": "ft_kd_subword"}
TEACHER_LIKE = ["teacher", "MiniLM-L6 + KD", "DistilmBERT + KD", "StaticKD (final)", "Model2Vec classifier + KD"]
OTHERS = ["fastText + KD", "TF-IDF + SVM + KD"]


def gain_block(correct_a: dict, correct_b: dict, focus_pairs, n_boot=N_PAIRED, seed=0) -> dict:
    """Paired article bootstrap. correct_a = correct vs reference A (editorial), correct_b = vs reference B
    (audited / human). gains = acc_B - acc_A per model; Δ StaticKD - model under A and B; group gain difference."""
    models = list(correct_a)
    n = len(next(iter(correct_a.values())))
    A = np.stack([correct_a[m] for m in models]).astype(float)
    B = np.stack([correct_b[m] for m in models]).astype(float)
    rng = np.random.default_rng(seed)
    bA, bB = np.empty((n_boot, len(models))), np.empty((n_boot, len(models)))
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        bA[b], bB[b] = A[:, i].mean(1), B[:, i].mean(1)
    fa, fb = A.mean(1), B.mean(1)
    ix = {m: k for k, m in enumerate(models)}
    out = {"gain": {}, "delta": {}, "group": {}}
    for m in models:
        g, gb = fb[ix[m]] - fa[ix[m]], bB[:, ix[m]] - bA[:, ix[m]]
        out["gain"][m] = {"acc_ref_a": float(fa[ix[m]]), "acc_ref_b": float(fb[ix[m]]), "gain": float(g),
                          "ci95": [float(v) for v in np.percentile(gb[:N_BOOT], [2.5, 97.5])], "p": p_two(gb)}
    s = ix["StaticKD (final)"]
    for m in focus_pairs:
        k = ix[m]
        da, db = bA[:, s] - bA[:, k], bB[:, s] - bB[:, k]
        out["delta"][m] = {"ref_a": {"delta": float(fa[s] - fa[k]), "ci95": [float(v) for v in np.percentile(da, [2.5, 97.5])], "p": p_two(da)},
                           "ref_b": {"delta": float(fb[s] - fb[k]), "ci95": [float(v) for v in np.percentile(db, [2.5, 97.5])], "p": p_two(db)},
                           "diff_in_diff": {"delta": float((fb[s] - fb[k]) - (fa[s] - fa[k])),
                                            "ci95": [float(v) for v in np.percentile(db - da, [2.5, 97.5])], "p": p_two(db - da)}}
    tl = [ix[m] for m in TEACHER_LIKE]
    ot = [ix[m] for m in OTHERS]
    gfull = (fb - fa)
    gboot = bB - bA
    d_full = gfull[tl].mean() - gfull[ot].mean()
    d_boot = gboot[:, tl].mean(1) - gboot[:, ot].mean(1)
    out["group"] = {"teacher_like": TEACHER_LIKE, "others": OTHERS, "mean_gain_teacher_like": float(gfull[tl].mean()),
                    "mean_gain_others": float(gfull[ot].mean()), "difference": float(d_full),
                    "ci95": [float(v) for v in np.percentile(d_boot, [2.5, 97.5])], "p": p_two(d_boot)}
    return out


def label_noise(numbers: dict) -> dict:
    out = {}
    inventory = json.load(open(INVENTORY_JSON, encoding="utf8"))
    out["label_audit_ranking"] = inventory["label_audit_ranking"]
    # ---- 300 audited articles: editorial label and final verified labels (after the recheck and the authors' decisions)
    from statickd.annotations import audit_final_labels, audit_items
    items = audit_items()
    final = audit_final_labels()
    df = pd.DataFrame({"doc_id": items["doc_id"].astype(str).to_numpy(), "label": items["editorial_label"].to_numpy()})
    df["verified"] = [list(final[d]) for d in df["doc_id"]]
    test = ev.eval_set("test")
    pos = pd.Series(np.arange(len(test)), index=test["doc_id"].astype(str))
    rows = pos.loc[df["doc_id"].astype(str)].to_numpy()
    y_ed = df["label"].map(LABELS.index).to_numpy()
    assert all(isinstance(v, list) and v for v in df["verified"]), "pending / unusable audit items"
    ca, cb = {}, {}
    check = {}
    for name, f in AUDIT_MODELS.items():
        pred = ev.load_logits(f, "test")[rows].argmax(1)
        ca[name] = pred == y_ed
        cb[name] = np.array([LABELS[p] in v for p, v in zip(pred, df["verified"])])
        check[name] = {"acc_editorial": float(ca[name].mean()), "acc_audited": float(cb[name].mean()),
                       "ranking_acc_editorial": inventory["label_audit_ranking"]["models"][name]["acc_editorial"],
                       "ranking_acc_audited": inventory["label_audit_ranking"]["models"][name]["acc_audited"]}
    out["audit_reproduces_label_audit_ranking"] = check
    out["audit"] = gain_block(ca, cb, ["teacher", "MiniLM-L6 + KD", "Model2Vec classifier + KD"])
    out["audit"]["n"] = int(len(df))
    out["audit"]["n_items_with_two_acceptable_labels"] = int(sum(len(v) > 1 for v in df["verified"]))
    out["note"] = ("ref_a = editorial label, ref_b = audited label (a prediction counts as correct when it is one of the "
                   "verified labels). Paired bootstrap over articles, 2,000 resamples, seed 0, CIs of gains from the first "
                   "1,000, CIs of Δ from all 2,000; p two-sided, unadjusted.")
    return out


# ============================================================================ StaticKD with 512 tokens
def statickd_len512(numbers: dict) -> dict:
    from statickd.student import StaticKDModel, encode

    model = StaticKDModel(FINAL_MODELS_DIR / "statickd")
    assert model.max_tokens == 1024
    out = {"max_tokens_default": model.max_tokens}
    LEN512_DIR.mkdir(parents=True, exist_ok=True)
    logits = {}
    for s in ("dev", "heldout", "test"):
        texts = ev.eval_set(s)["text"].tolist()
        f = LEN512_DIR / f"statickd_len512__{s}.npz"
        model.max_tokens = 1024
        ids_full = encode(model.tokenizer, texts, 10**9)
        n_tok = np.array([len(i) for i in ids_full])
        model.max_tokens = 512
        t0 = time.time()
        L = np.concatenate([model.logits(texts[i:i + 512]) for i in range(0, len(texts), 512)]).astype(np.float32)
        np.savez_compressed(f, logits=L)
        logits[s] = L
        view_idx = ev.eval_view(s).index.to_numpy()
        out.setdefault("token_counts", {})[s] = {"median_tokens": float(np.median(n_tok[view_idx])),
                                                 "share_over_512": float((n_tok[view_idx] > 512).mean()),
                                                 "share_over_1024": float((n_tok[view_idx] > 1024).mean())}
        # procedure check: 1024-token logits reproduce the stored StaticKD logits
        if s == "dev":
            model.max_tokens = 1024
            chk = np.concatenate([model.logits(texts[i:i + 512]) for i in range(0, len(texts), 512)])
            out["check_1024_vs_stored_dev_max_abs"] = float(np.abs(chk - ev.load_logits("statickd", "dev")).max())
        print(f"[StaticKD 512 tokens] {s} {time.time() - t0:.0f}s", flush=True)
    t_test = ev.macro_f1(ev.eval_view("test").y.to_numpy(), ev.pred_view("teacher", "test"))
    for s in ("dev", "heldout", "test"):
        view = ev.eval_view(s)
        y = view.y.to_numpy()
        cl = None if s == "dev" else view.cluster.to_numpy()
        p5 = logits[s][view.index.to_numpy()].argmax(1)
        comp = {"statickd": ev.pred_view("statickd", s), "minilm_kd_len512": ev.pred_view("minilm_kd_t1_len512", s),
                "distilmbert_kd_len512": ev.pred_view("distilmbert_kd_len512", s)}
        r = {"macro_f1": ev.macro_f1(y, p5), "accuracy": acc(y, p5), "statickd_1024_macro_f1": ev.macro_f1(y, comp["statickd"]),
             "statickd_1024_accuracy": acc(y, comp["statickd"]), "argmax_agreement_with_1024": float((p5 == comp["statickd"]).mean())}
        for metric_name, metric in (("macro_f1", ev.macro_f1), ("accuracy", acc)):
            vals = {"s512": np.empty(N_PAIRED), **{k: np.empty(N_PAIRED) for k in comp}}
            for b, i in enumerate(ev.bootstrap_samples(len(y), cl, N_PAIRED, 0)):
                vals["s512"][b] = metric(y[i], p5[i])
                for k, p in comp.items():
                    vals[k][b] = metric(y[i], p[i])
            r[f"{metric_name}_ci95"] = ci_from(vals["s512"])
            blk = {k: paired_from([metric(y, p5)], [metric(y, comp[k])], [vals["s512"]], [vals[k]]) for k in comp}
            for b_, ph in zip(blk.values(), ev.holm([b_["p"] for b_ in blk.values()])):
                b_["p_holm3"] = float(ph)
            r[f"paired_{metric_name}_statickd512_minus"] = blk
        if s == "test":
            r["lang_macro_f1"] = ev.grouped_macro_f1(y, p5, view.lang.to_numpy())
            r["pct_teacher"] = r["macro_f1"] / t_test
        out[s] = r
    return out


# ============================================================================ teacher confidence
def teacher_confidence() -> dict:
    pool = load_distillation_pool()
    P = softmax(np.stack(pool["teacher_logits"].to_numpy()))
    ent = -(P * np.log(np.clip(P, 1e-300, None))).sum(1)
    mx = P.max(1)
    out = {}
    parts = {"emmediatopic_train": pool.source.eq("emmediatopic").to_numpy(),
             "ccnews_all": pool.source.isin(["ccnews", "ccnews_extra"]).to_numpy(),
             "ccnews": pool.source.eq("ccnews").to_numpy(), "ccnews_extra": pool.source.eq("ccnews_extra").to_numpy(),
             "ccnews_in_emm_languages": (pool.source.isin(["ccnews", "ccnews_extra"]) & pool.lang.isin(["ca", "el", "hr", "sl"])).to_numpy(),
             "ccnews_other_languages": (pool.source.isin(["ccnews", "ccnews_extra"]) & ~pool.lang.isin(["ca", "el", "hr", "sl"])).to_numpy(),
             "all": np.ones(len(pool), bool)}
    for k, m in parts.items():
        out[k] = {"n": int(m.sum()), "entropy_mean_nats": float(ent[m].mean()), "entropy_median_nats": float(np.median(ent[m])),
                  "entropy_mean_normalised": float(ent[m].mean() / np.log(NUM_LABELS)),
                  "maxprob_mean": float(mx[m].mean()), "maxprob_median": float(np.median(mx[m])),
                  "share_maxprob_gt_0.9": float((mx[m] > 0.9).mean()), "share_maxprob_lt_0.5": float((mx[m] < 0.5).mean())}
    out["note"] = "teacher softmax at tau = 1 of the teacher logits of the distillation data; entropy in nats, max log(17) = 2.833"
    return out


# ============================================================================ per-label scores and thresholds
def per_label_thresholds() -> dict:
    from sklearn.metrics import precision_recall_fscore_support

    view = ev.eval_view("test")
    y = view.y.to_numpy()
    out = {}
    for m, k in (("statickd", "statickd"), ("teacher", "teacher"), ("minilm_kd", "minilm_kd_t1")):
        P = softmax(ev.logits_view(k, "test"))
        pred, conf = P.argmax(1), P.max(1)
        pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=list(range(NUM_LABELS)), zero_division=0)
        r = {"per_label": {LABELS[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]), "support": int(sup[i]),
                                      "n_predicted": int((pred == i).sum())} for i in range(NUM_LABELS)},
             "accuracy": acc(y, pred), "macro_f1": ev.macro_f1(y, pred), "thresholds": {}}
        for th in (0.5, 0.7, 0.9):
            keep = conf >= th
            t = {"coverage": float(keep.mean()), "n_kept": int(keep.sum()), "precision_kept": acc(y[keep], pred[keep]),
                 "macro_f1_kept": ev.macro_f1(y[keep], pred[keep]), "per_label": {}}
            for i in range(NUM_LABELS):
                pk = keep & (pred == i)
                t["per_label"][LABELS[i]] = {"n_kept_predicted": int(pk.sum()),
                                            "precision": float((y[pk] == i).mean()) if pk.any() else None,
                                            "coverage_of_predictions": float(pk.sum() / max(1, (pred == i).sum())),
                                            "recall": float((pk & (y == i)).sum() / max(1, (y == i).sum()))}
            r["thresholds"][str(th)] = t
        out[m] = r
    out["note"] = ("coverage = share of test articles with max probability >= threshold; precision_kept = accuracy of the kept "
                   "predictions; per label: precision of the kept predictions of that label, coverage_of_predictions = share "
                   "of that label's predictions that are kept, recall = kept and correct / gold articles of the label")
    return out


# ============================================================================ operating regime
def operating_regime() -> dict:
    b = pd.read_json(CPU_BENCHMARK, lines=True)
    if "run" not in b:
        b["run"] = 0
    sd = pd.read_json(released_or_local(OUT_DIR / "sdstyle" / "cpu_benchmark.jsonl", MEASUREMENTS_DIR / "sdstyle_cpu_benchmark.jsonl"),
                      lines=True).drop_duplicates(["model", "threads", "run"], keep="last")
    b = pd.concat([b, sd[sd.model.str.startswith("sdstyle")]], ignore_index=True).drop_duplicates(["model", "threads", "run"], keep="last")
    med = b.groupby(["model", "threads"])[["docs_per_sec", "rss_model_mb", "rss_peak_mb", "size_mb"]].median().reset_index()
    out = {}
    for m, g in med.groupby("model"):
        one = g[g.threads == 1].iloc[0]
        four = g[g.threads == 4].iloc[0] if (g.threads == 4).any() else None
        r = {"docs_per_sec_1c": float(one.docs_per_sec), "rss_model_mb_1c": float(one.rss_model_mb), "rss_peak_mb_1c": float(one.rss_peak_mb),
             "size_mb": float(one.size_mb)}
        for n, tag in ((1e6, "1M"), (1e8, "100M")):
            r[f"cores_{tag}_per_day"] = n / 86400 / r["docs_per_sec_1c"]
            r[f"processes_{tag}_ceil"] = int(np.ceil(r[f"cores_{tag}_per_day"]))
            r[f"ram_mb_{tag}_ceil_processes"] = r[f"processes_{tag}_ceil"] * r["rss_model_mb_1c"]
        if four is not None:
            r["docs_per_sec_4c"] = float(four.docs_per_sec)
            r["rss_model_mb_4c"] = float(four.rss_model_mb)
        out[m] = r
    return {"models": out, "note": ("median over the stored repetitions per (model, threads); Sparse-Distillation-style models "
                                    "from their own benchmark session (sdstyle_cpu_benchmark.jsonl); "
                                    "cores = articles per day / 86,400 / single-core throughput (24 h at full load, no headroom); "
                                    "RAM per process = model RSS increase at 1 thread; one single-threaded process per core")}


# ============================================================================ manifest fields
def manifest_fields() -> dict:
    out = {}
    paths = {"released manifest (testset_manifest/test_manifest.csv)": TEST_MANIFEST}
    for k, p in paths.items():
        if not p.exists():
            out[k] = "missing"
            continue
        m = pd.read_csv(p, dtype=str)
        cc = m[m.source == "ccnews_jsonld"]
        out[k] = {"fields": m.columns.tolist(), "n": len(m), "ccnews_n": len(cc),
                  "ccnews_with_warc_file": int(cc["warc_file"].notna().sum()) if "warc_file" in m else 0,
                  "has_byte_offset_field": any("offset" in c.lower() for c in m.columns),
                  "has_warc_record_id_field": any("record" in c.lower() for c in m.columns),
                  "example_ccnews": cc.iloc[0][[c for c in ("doc_id", "url", "warc_file", "text_sha1") if c in m]].to_dict()}
    # files of a test set built locally with the construction pipeline (not part of the data record)
    if UNIFIED_TEST_PATH.exists():
        t = pd.read_json(UNIFIED_TEST_PATH, lines=True, nrows=1)
        out["unified_test_jsonl_fields (src/statickd/testset/unified.py)"] = t.columns.tolist()
    if (TESTSET_DIR / "pool.parquet").exists():
        out["pool_parquet_fields"] = pd.read_parquet(TESTSET_DIR / "pool.parquet", columns=None).columns.tolist()
    out["extraction_record_fields_note"] = ("src/statickd/testset/jsonld.py stores per extracted page: url, canonical, domain, ..., "
                                            "warc_date (WARC-Date header), warc (WARC file name); it does not store the byte offset "
                                            "or the WARC-Record-ID of the record")
    return out


def main() -> None:
    t_all = time.time()
    numbers = json.load(open(PAPER_NUMBERS, encoding="utf8"))
    inventory = json.load(open(INVENTORY_JSON, encoding="utf8"))
    test = ev.eval_view("test")
    only = set(sys.argv[1:])
    res = json.loads(OUT_JSON.read_text(encoding="utf8")) if (only and OUT_JSON.exists()) else {}
    timings = res.get("timings_s", {})
    for name, fn in (("stratified_bootstrap", lambda: stratified_bootstrap(test, numbers, inventory)), ("ece", lambda: ece(test)),
                     ("label_noise", lambda: label_noise(numbers)), ("statickd_len512", lambda: statickd_len512(numbers)),
                     ("teacher_confidence", teacher_confidence), ("per_label_thresholds", per_label_thresholds),
                     ("operating_regime", operating_regime), ("manifest_fields", manifest_fields)):
        if only and name not in only:
            continue
        t0 = time.time()
        res[name] = fn()
        timings[name] = round(time.time() - t0, 1)
        print(f"== {name} done in {timings[name]}s", flush=True)
        OUT_JSON.write_text(json.dumps(jsonable(res), indent=1, ensure_ascii=False), encoding="utf8")
    res["timings_s"] = timings
    res["total_s" if not only else "last_partial_run_s"] = round(time.time() - t_all, 1)
    OUT_JSON.write_text(json.dumps(jsonable(res), indent=1, ensure_ascii=False), encoding="utf8")
    print("written", OUT_JSON)


if __name__ == "__main__":
    main()
