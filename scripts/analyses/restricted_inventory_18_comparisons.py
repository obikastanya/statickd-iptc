"""Restricted label inventory (Table S10) with the 18 model comparisons of the significance table.

Same procedure as stratified_bootstrap_and_label_checks.stratified_bootstrap (restricted_logits of
label_inventory_and_frozen_ensemble.py, gold labels per source as mask, ties to the lowest label index), unstratified
site-cluster bootstrap B = 2,000 seed 0, p = 2(k+1)/(B+1). The 14 comparisons of the significance table must
reproduce converted_p_values.json (restricted_family14); the four further models (frozen-embedding ensemble, folded
linear-head Model2Vec ensemble, MiniLM-L6 and DistilmBERT with 512 tokens) are added and Holm runs over all 18.

Usage (from the project root):
    python scripts/analyses/restricted_inventory_18_comparisons.py
Output: ANALYSES_DIR/restricted_inventory_18_comparisons.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analyses"))
import numpy as np  # noqa: E402

from statickd import evaluation as ev  # noqa: E402
from statickd.config import NUM_LABELS  # noqa: E402
from statickd.paths import ANALYSES_DIR  # noqa: E402
from label_inventory_and_frozen_ensemble import MAIN, restricted_logits  # noqa: E402
from stratified_bootstrap_and_label_checks import test_logits  # noqa: E402

RES = ANALYSES_DIR
B = 2000
converted = json.loads((RES / "converted_p_values.json").read_text(encoding="utf8"))["restricted_family14"]
test = ev.eval_view("test")
y, src, cl = test.y.to_numpy(), test.source.to_numpy(), test.cluster.to_numpy()
mask = np.zeros((len(y), NUM_LABELS), bool)
for s in np.unique(src):
    mask[np.ix_(src == s, np.unique(y[src == s]))] = True
models = [m for m in MAIN if m != "statickd"] + ["frozen_ens", "m2v_lin_ens", "minilm_kd_len512", "distilmbert_kd_len512"]


def logits(m):
    if m == "m2v_lin_ens":
        return ev.load_logits("m2v_lin_nonorm_ens012_folded", "test")
    return test_logits(m)


pr = {m: restricted_logits(logits(m), mask).argmax(1) for m in ["statickd", *models]}
full = {m: ev.macro_f1(y, p) for m, p in pr.items()}
vals = {m: np.empty(B) for m in pr}
for b, i in enumerate(ev.bootstrap_samples(len(y), cl, B, 0)):
    for m, p in pr.items():
        vals[m][b] = ev.macro_f1(y[i], p[i])
out = {"B": B, "rows": {}}
for m in models:
    d = vals["statickd"] - vals[m]
    k = int(min((d <= 0).sum(), (d >= 0).sum()))
    out["rows"][m] = {"macro_f1_restricted": full[m], "delta": full["statickd"] - full[m],
                      "ci95": [float(x) for x in np.percentile(d[:1000], [2.5, 97.5])], "k": k,
                      "p": min(1.0, 2 * (k + 1) / (B + 1))}
    if m in converted:
        out["rows"][m]["p_converted"] = converted[m]["p"]
        out["rows"][m]["reproduces_converted_p"] = abs(converted[m]["p"] - out["rows"][m]["p"]) < 1e-12
for m, h in zip(models, ev.holm([out["rows"][m]["p"] for m in models])):
    out["rows"][m]["holm18"] = float(h)
    out["rows"][m]["holm14"] = converted.get(m, {}).get("holm")
out["statickd_restricted"] = full["statickd"]
(RES / "restricted_inventory_18_comparisons.json").write_text(json.dumps(out, indent=1), encoding="utf8")
for m, r in out["rows"].items():
    print(f"{m:24s} f1r={r['macro_f1_restricted']:.4f} d={r['delta']:+.4f} ci={r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f} p={r['p']:.4f} "
          f"holm18={r['holm18']:.4f} holm14={r['holm14']} repro={r.get('reproduces_converted_p')}")
