"""Holm families defined by research question (the multiplicity correction of the significance and equivalence tests).

The model-comparison family holds every comparison of StaticKD with another model on the test set:
  SIG_model_18 = the 14 paired tests of the significance table + the frozen-embedding ensemble, the folded
                 linear-head Model2Vec ensemble, MiniLM-L6 512 tokens and DistilmBERT 512 tokens;
  EQ_model_20  = the 15 TOSTs of the model comparison (incl. cascade vs ONNX int8 teacher) + the TOSTs of the same
                 four models and of StaticKD with 512 tokens against StaticKD.
The ablation families (14 paired, 14 TOST) are the same as in holm_families_and_bootstrap_checks.py. No new
resampling: the p-values ((k+1)/(B+1) convention) come from holm_families_and_bootstrap_checks.json (B = 2,000 seed 0
and B = 20,000 seed 1, unstratified and stratified by source; seed + cluster bootstrap) and converted_p_values.json
(mean of per-source macro-F1, stratified). For every merged row, "holm_separate_family" is the Holm p-value within the
separate family of holm_families_and_bootstrap_checks.py (SIG_main_14 / SIG_variants_4, EQ_model_15 / EQ_variants_5).
Also: accuracy differences of the four model variants (for the significance table), from the released predictions.

Usage (from the project root):
    python scripts/analyses/holm_families_by_research_question.py
Output: ANALYSES_DIR/holm_families_by_research_question.json (and a printed summary).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402

from statickd import evaluation as ev  # noqa: E402
from statickd.paths import ANALYSES_DIR  # noqa: E402

RES = ANALYSES_DIR
checks = json.loads((RES / "holm_families_and_bootstrap_checks.json").read_text(encoding="utf8"))
converted = json.loads((RES / "converted_p_values.json").read_text(encoding="utf8"))


def holm(ps):
    return [float(x) for x in ev.holm(np.asarray(ps, float))]


def merge(fams, names, kind):
    rows = {}
    for n in names:
        for k, v in fams[n]["rows"].items():
            rows[k] = {"delta": v["delta"], "p": v[kind]["p"], "holm_separate_family": v[kind]["holm"], "separate_family": n,
                       **({"ci90": v["tost"]["ci90"]} if kind == "tost" else {"ci95": v["ci95"]})}
    for k, h in zip(rows, holm([r["p"] for r in rows.values()])):
        rows[k]["holm"] = h
        rows[k]["pass"] = h < 0.05
        rows[k]["pass_separate_family"] = rows[k]["holm_separate_family"] < 0.05
    return {"m": len(rows), "rows": rows, "smallest_holm": min(r["holm"] for r in rows.values()),
            "decision_changes": {k: [r["pass_separate_family"], r["pass"]] for k, r in rows.items()
                                 if r["pass"] != r["pass_separate_family"]}}


out = {}
for cond in ("unstratified", "stratified"):
    for tag, fams in (("B2000", checks["families"][cond]["present"]["families"]),
                      ("B20000", checks["families_large_b"][cond]["families"])):
        key = f"{cond}_{tag}"
        out[key] = {"SIG_model_18": merge(fams, ["SIG_main_14", "SIG_variants_4"], "two_sided"),
                    "EQ_model_20": merge(fams, ["EQ_model_15", "EQ_variants_5"], "tost"),
                    "SIG_ablation_14": {k: v["two_sided"]["holm"] for k, v in fams["SIG_ablation_14"]["rows"].items()},
                    "EQ_ablation_14": {k: v["tost"]["holm"] for k, v in fams["EQ_ablation_14"]["rows"].items()}}
        if "EQ_all_34" in fams:
            out[key]["EQ_all_34"] = fams["EQ_all_34"]

# B = 2,000 against B = 20,000: same decisions?
for cond in ("unstratified", "stratified"):
    a, b = out[f"{cond}_B2000"], out[f"{cond}_B20000"]
    out[f"{cond}_B2000_vs_B20000_same_decisions"] = {
        f: [k for k in a[f]["rows"] if a[f]["rows"][k]["pass"] != b[f]["rows"][k]["pass"]] for f in ("SIG_model_18", "EQ_model_20")}

# seed + cluster bootstrap: model comparisons with a random three-seed ensemble, 18 tests
m = checks["hierarchical_bootstrap"]["models"]
ps = {k: v["two_sided"]["p"] for k, v in m.items()}
out["hierarchical_models_18"] = {k: {"delta": m[k]["delta_mean_over_120_ensembles"], "p": p, "holm14": m[k]["two_sided"].get("holm"),
                                     "holm": h}
                                 for (k, p), h in zip(ps.items(), holm(list(ps.values())))}

# mean of per-source macro-F1 (stratified bootstrap), 18 tests
fam = {k: {"delta": v["delta"], "p": v["p"], "holm14": v["holm"]} for k, v in converted["mean_per_source_stratified_family14"].items()}
for k, v in converted["mean_per_source_stratified_extra"].items():
    fam[k] = {"delta": v["delta"], "p": v["p"], "holm14": None}
fam["m2v_lin_ens"] = {"delta": converted["m2v_lin_ens_mean_per_source"]["delta"], "p": converted["m2v_lin_ens_mean_per_source"]["p"],
                      "holm14": None}
for k, h in zip(fam, holm([v["p"] for v in fam.values()])):
    fam[k]["holm"] = h
out["mean_per_source_stratified_18"] = fam

# accuracy differences StaticKD - model for the four model variants (test set)
view = ev.eval_view("test")
idx, y = view.index.to_numpy(), view.y.to_numpy()
acc = lambda p: float((p == y).mean())  # noqa: E731
p_s = ev.pred_view("statickd", "test")
variants = {"frozen_ens": ev.pred_view("frozen_ens012", "test"),
            "m2v_lin_ens": ev.pred_view("m2v_lin_nonorm_ens012_folded", "test"),
            "minilm_kd_len512": ev.pred_view("minilm_kd_t1_len512", "test"),
            "distilmbert_kd_len512": ev.pred_view("distilmbert_kd_len512", "test")}
out["delta_accuracy_variants"] = {k: acc(p_s) - acc(p) for k, p in variants.items()}
out["macro_f1_variants"] = {k: float(ev.macro_f1(y, p)) for k, p in variants.items()}

(RES / "holm_families_by_research_question.json").write_text(json.dumps(out, indent=1), encoding="utf8")
for key in ("unstratified_B2000", "stratified_B2000", "unstratified_B20000", "stratified_B20000"):
    for f in ("SIG_model_18", "EQ_model_20"):
        F = out[key][f]
        print(f"== {key} {f} m={F['m']} smallest Holm {F['smallest_holm']:.4f} changes {F['decision_changes']}")
        for k, r in F["rows"].items():
            print(f"   {k:30s} d={r['delta']:+.4f} p={r['p']:.4f} holm_separate={r['holm_separate_family']:.4f} holm={r['holm']:.4f} "
              f"pass={r['pass']}")
print("B2k vs B20k", {c: out[f"{c}_B2000_vs_B20000_same_decisions"] for c in ("unstratified", "stratified")})
print("== seed + cluster bootstrap, models 18")
for k, r in out["hierarchical_models_18"].items():
    print(f"   {k:30s} d={r['delta']:+.4f} p={r['p']:.4f} holm14={r['holm14']} holm={r['holm']:.4f}")
print("== mean per source stratified 18")
for k, r in out["mean_per_source_stratified_18"].items():
    print(f"   {k:30s} d={r['delta']:+.4f} p={r['p']:.4f} holm14={r['holm14']} holm={r['holm']:.4f}")
print("delta acc", out["delta_accuracy_variants"], out["macro_f1_variants"])
