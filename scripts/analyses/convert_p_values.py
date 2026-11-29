"""p-value convention: convert every stored bootstrap p-value of the paper to the (k+1)/(B+1) convention.

holm_families_and_bootstrap_checks.py recomputes the test-set families (SIG_main, SIG_variants, SIG_ablation, EQ_*).
This script covers every other bootstrap p-value that the paper prints:

  * stored raw values (B = 2,000, ties in both tails, p_raw = 2k/B two-sided or k/B for TOST) are converted with
        two-sided  p = 2(k+1)/(B+1) = (p_raw * B + 2)/(B + 1)
        TOST       p = (k+1)/(B+1)   = (p_raw * B + 1)/(B + 1)
    and Holm adjustments that depend on them are recomputed;
  * the ablation families on the development set and the held-out set (Table ablation, stars) store only Holm
    values in PAPER_NUMBERS, so their raw tail counts are recomputed here with the call of the main analysis
    (ev.paired_bootstrap_seeds, 2,000 resamples, seed 0; documents on dev, site clusters on held-out). The script
    checks that the raw convention (p = 2k/B) reproduces the published Holm values before converting.

Inputs (ANALYSES_DIR): stratified_bootstrap_and_label_checks.json, label_inventory_and_frozen_ensemble.json,
variant_statistics.json, bbc_site_overlap_check.json and, if present, sdstyle/analysis.json; the released predictions;
and PAPER_NUMBERS (written by the notebook, so run the notebook first).

Usage (from the project root):
    python scripts/analyses/convert_p_values.py
Output: ANALYSES_DIR/converted_p_values.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from statickd import evaluation as ev  # noqa: E402
from statickd import experiments as ex  # noqa: E402
from statickd.paths import ANALYSES_DIR, PAPER_NUMBERS  # noqa: E402

RES = ANALYSES_DIR
B = 2000


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def two(p_raw: float) -> dict:
    k = int(round(p_raw * B / 2))
    assert abs(2 * k / B - p_raw) < 1e-9, p_raw
    return {"p_raw": p_raw, "k": k, "p": 2 * (k + 1) / (B + 1)}


def tost(p_raw: float) -> dict:
    k = int(round(p_raw * B))
    assert abs(k / B - p_raw) < 1e-9, p_raw
    return {"p_raw": p_raw, "k": k, "p": (k + 1) / (B + 1)}


def holm(ps):
    return [float(x) for x in ev.holm(np.asarray(ps, float))]


def family(raw: dict, kind=two) -> dict:
    conv = {m: kind(p) for m, p in raw.items()}
    names = list(conv)
    for m, h_old, h_new in zip(names, holm([raw[m] for m in names]), holm([conv[m]["p"] for m in names])):
        conv[m]["holm_raw"] = h_old
        conv[m]["holm"] = h_new
    return conv


out = {"B": B, "convention": "two-sided 2(k+1)/(B+1), TOST (k+1)/(B+1), ties in the tail"}
checks = load("stratified_bootstrap_and_label_checks.json")
inventory = load("label_inventory_and_frozen_ensemble.json")
variants = load("variant_statistics.json")
bbc = load("bbc_site_overlap_check.json")
sdstyle = (json.loads((RES / "sdstyle" / "analysis.json").read_text(encoding="utf-8"))
           if (RES / "sdstyle" / "analysis.json").exists() else None)

# 1. mean of per-source macro-F1, stratified bootstrap, family of 14 (main text, accuracy results)
fam = checks["stratified_bootstrap"]["stratified"]["mean_per_source"]["paired_family14"]
out["mean_per_source_stratified_family14"] = family({m: v["p"] for m, v in fam.items()})
for m, v in fam.items():
    assert abs(out["mean_per_source_stratified_family14"][m]["holm_raw"] - v["p_holm14"]) < 1e-9, m
    out["mean_per_source_stratified_family14"][m]["delta"] = v["delta"]
ext = checks["stratified_bootstrap"]["stratified"]["mean_per_source"]["paired_extra"]
out["mean_per_source_stratified_extra"] = {m: {**two(v["p"]), "delta": v["delta"]} for m, v in ext.items()}

# 2. restricted label inventory, unstratified, family of 14 (Table S10)
fam = checks["stratified_bootstrap"]["unstratified"]["paired_restricted"]["family14"]
out["restricted_family14"] = family({m: v["p"] for m, v in fam.items()})
for m, v in fam.items():
    assert abs(out["restricted_family14"][m]["holm_raw"] - v["p_holm14"]) < 1e-9, m
    out["restricted_family14"][m].update({"delta": v["delta"], "ci95": v["ci95"]})

# 3. linear-head Model2Vec: single seeds vs the 10 final-recipe runs, and the ensemble on the mean per source
s = variants["model2vec_linear_head_seeds"]["seeds_vs_final_recipe_runs"]["test_macro"]
assert s["n_boot"] == B
out["m2v_lin_seeds_vs_final_test_macro"] = {**two(s["p"]), "delta": s["delta"]}
s = variants["model2vec_linear_head_seeds"]["mean_per_source"]["m2v_lin_nonorm_ens012_folded"]["paired_ref_minus"]
assert s["n_boot"] == B
out["m2v_lin_ens_mean_per_source"] = {**two(s["p"]), "delta": s["delta"]}

# 4. SD-style 0.13B vs 0.27B (seed means, test)
if sdstyle is not None:
    out["sdstyle_size_test"] = {**two(sdstyle["size_check"]["test"]["p_boot"]),
                                "delta": sdstyle["size_check"]["test"]["seed_avg_delta_large_minus_small"]}

# 5. label noise: StaticKD - teacher and StaticKD - MiniLM-L6 accuracy on the audited labels
noise = checks["label_noise"]
out["label_noise"] = {}
for sub in ("audit",):
    for m in ("teacher", "MiniLM-L6 + KD"):
        for ref in ("ref_a", "ref_b", "diff_in_diff"):
            v = noise[sub]["delta"][m][ref]
            out["label_noise"][f"{sub}/{m}/{ref}"] = {**two(v["p"]), "delta": v["delta"], "ci95": v["ci95"]}
    v = noise[sub]["group"]
    out["label_noise"][f"{sub}/group"] = {**two(v["p"]), "difference": v["difference"], "ci95": v["ci95"]}

# 6. without the 694 same-site same-language BBC articles (bbc_site_overlap_check.py)
sub = bbc["subsets"]["without_bbc_same_site_same_language_in_distillation"]["statickd_minus"]
out["site_overlap_694"] = {m: {**two(v["p_two_sided"]), "delta": v["delta"]} for m, v in sub.items()}
out["site_overlap_694"]["model2vec_clf_tost"] = tost(sub["model2vec_clf"]["tost"]["p"])

# 7. frozen-embedding ensemble on dev and held-out (label_inventory_and_frozen_ensemble.py)
fz = inventory["frozen_ensemble"]["paired_statickd_minus_frozen_ens"]
out["frozen_ens"] = {f"{s}/{m}": {**two(fz[s][m]["p"]), "delta": fz[s][m]["delta"]}
                     for s in ("dev", "heldout", "test") for m in ("macro_f1", "accuracy")}

# 8. ECE difference
out["ece"] = {k: {**two(checks["ece"][k]["diff_statickd_minus_teacher"]["p"]),
                  "delta": checks["ece"][k]["diff_statickd_minus_teacher"]["delta"]}
              for k in ("dev_document", "test_site-cluster", "test_stratified")}

# 9. ablation families on dev (documents) and held-out (site clusters): raw tail counts recomputed with the main-analysis call
numbers = json.loads(PAPER_NUMBERS.read_text(encoding="utf-8"))
acc = lambda y, p: float((y == p).mean())  # noqa: E731
sets = {"dev_macro": ("dev", ev.macro_f1), "heldout_acc": ("heldout", acc)}
abl = [c for c in ex.ABLATIONS if c != "full"]
out["ablation_dev_heldout"] = {}
for metric, (sn, fn) in sets.items():
    view = ev.eval_view(sn)
    y = view.y.to_numpy()
    cl = None if sn == "dev" else view.cluster.to_numpy()
    pb = [ev.pred_view(ex.run_name("full", s), sn) for s in ex.MAIN_SEEDS]
    raw = {}
    for c in abl:
        pa = [ev.pred_view(ex.run_name(c, s), sn) for s in ex.ABLATIONS[c][2]]
        r = ev.paired_bootstrap_seeds(y, pa, pb, metric=fn, clusters=cl, n_boot=B)
        raw[c] = r["p"]
    conv = family(raw)
    for c in abl:
        old = numbers[f"ablboot.{c}.{metric}.p"]
        conv[c]["paper_holm_printed"] = old
        o = conv[c]["holm_raw"]
        printed = "$<$0.001" if o < 0.001 else f"{o:.3f}"
        conv[c]["reproduces_paper"] = printed == old
        conv[c]["star_raw_convention"] = o < 0.05
        conv[c]["star_converted"] = conv[c]["holm"] < 0.05
    out["ablation_dev_heldout"][metric] = conv

(RES / "converted_p_values.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def show(name, d):
    print("==", name)
    for k, v in d.items():
        if isinstance(v, dict) and "p" in v:
            extra = " ".join(f"{x}={v[x]:.4f}" if isinstance(v[x], float) else f"{x}={v[x]}"
                             for x in ("holm_raw", "holm", "delta", "difference", "reproduces_paper", "star_raw_convention", "star_converted") if x in v)
            print(f"  {k:40s} p_raw={v['p_raw']:.4f} k={v['k']} p={v['p']:.4f} {extra}")


for name, d in out.items():
    if isinstance(d, dict):
        if name == "ablation_dev_heldout":
            for m, dd in d.items():
                show(f"{name}/{m}", dd)
        elif all(isinstance(v, dict) for v in d.values()) and any("p" in v for v in d.values()):
            show(name, d)
        elif "p" in d:
            show(name, {name: d})
