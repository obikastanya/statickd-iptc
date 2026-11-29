"""Calibration on cleaner labels: ECE of StaticKD and the teacher against human and audited labels.

Same ECE as the paper (statickd.evaluation.ece: top-1 confidence, 15 equal-width bins, softmax at tau = 1).
Subsets:
  (i)   the 100 articles of the blind double annotation, adjudicated main topic
        (statickd.annotations.blind_double_labels);
  (ii)  the 300 audit articles, final audited labels (statickd.annotations.audit_final_labels, as the label-noise
        part of stratified_bootstrap_and_label_checks.py; a prediction is correct when it is one of the verified labels);
  (iii) the MN-DS part of the test set (755 articles, human IPTC labels), site-cluster bootstrap;
  and, for reference, the editorial labels of (i) and (ii) and the whole test set.
Bootstrap: 2,000 resamples (seed 0) by article for (i) and (ii), by site cluster for (iii) and the whole test set;
95% CIs from the first 1,000 resamples (paper convention); paired difference StaticKD - teacher with p = 2(k+1)/(B+1).
Inputs: the released predictions and annotations of the data record.

Usage (from the project root):
    python scripts/analyses/ece_on_cleaner_labels.py
Output: ANALYSES_DIR/ece_on_cleaner_labels.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from statickd import evaluation as ev  # noqa: E402
from statickd.config import LABELS  # noqa: E402
from statickd.data import softmax  # noqa: E402
from statickd.annotations import audit_final_labels, audit_items, blind_double_labels  # noqa: E402
from statickd.paths import ANALYSES_DIR  # noqa: E402

B, N_CI = 2000, 1000
test = ev.eval_set("test")
pos = pd.Series(np.arange(len(test)), index=test["doc_id"].astype(str))
P = {m: softmax(ev.load_logits(m, "test")) for m in ("statickd", "teacher")}


def ece_sets(probs, ok_fn, rows):
    """ECE where correctness is given by ok_fn(pred_index_array, rows) (allows label sets)."""
    pr = probs[rows]
    conf, pred = pr.max(1), pr.argmax(1)
    correct = ok_fn(pred)
    bins = np.minimum((conf * 15).astype(int), 14)
    tot = 0.0
    for b in range(15):
        m = bins == b
        if m.any():
            tot += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(tot), float(correct.mean()), float(conf.mean())


def run(name, rows, ok_of_rows, clusters=None):
    """ok_of_rows(sub_idx) -> function(pred) giving correctness for the resampled rows."""
    full = {m: ece_sets(P[m], ok_of_rows(np.arange(len(rows))), rows) for m in P}
    vals = {m: np.empty(B) for m in P}
    for b, i in enumerate(ev.bootstrap_samples(len(rows), clusters, B, 0)):
        for m in P:
            vals[m][b] = ece_sets(P[m], ok_of_rows(i), rows[i])[0]
    d = vals["statickd"] - vals["teacher"]
    k = int(min((d <= 0).sum(), (d >= 0).sum()))
    res = {"n": int(len(rows))}
    for m in P:
        res[m] = {"ece": full[m][0], "accuracy": full[m][1], "mean_confidence": full[m][2],
                  "ci95": [float(x) for x in np.percentile(vals[m][:N_CI], [2.5, 97.5])]}
    res["diff_statickd_minus_teacher"] = {"delta": full["statickd"][0] - full["teacher"][0],
                                          "ci95": [float(x) for x in np.percentile(d[:N_CI], [2.5, 97.5])],
                                          "p": min(1.0, 2 * (k + 1) / (B + 1)), "k": k}
    print(name, json.dumps(res), flush=True)
    return res


out = {"definition": "ev.ece (top-1 confidence, 15 equal-width bins), softmax at tau=1; CIs first 1,000 of 2,000 resamples"}
y_all = test["label"].map(LABELS.index).to_numpy()

# whole test set (reproduces the paper: 0.139 / 0.245)
view = ev.eval_view("test")
rows_all = view.index.to_numpy()
out["test_all_editorial_or_human"] = run("test", rows_all, lambda i: (lambda p, yy=y_all[rows_all][i]: p == yy),
                                         view.cluster.to_numpy())

# (i) blind double annotation, 100 articles
h = blind_double_labels()
assert len(h) == 100 and h["adjudicated_main_topic"].isin(LABELS).all()
r100 = pos.loc[h["doc_id"].astype(str)].to_numpy()
assert (test["label"].to_numpy()[r100] == h["editorial_label"].to_numpy()).all()
y_hu = h["adjudicated_main_topic"].map(LABELS.index).to_numpy()
y_ed = h["editorial_label"].map(LABELS.index).to_numpy()
out["human100_adjudicated"] = run("human100", r100, lambda i: (lambda p, yy=y_hu[i]: p == yy))
out["human100_editorial"] = run("human100_ed", r100, lambda i: (lambda p, yy=y_ed[i]: p == yy))

# (ii) 300 audited articles (final labels as stratified_bootstrap_and_label_checks.label_noise)
items = audit_items()
final = audit_final_labels()
df = pd.DataFrame({"doc_id": items["doc_id"].astype(str).to_numpy(), "label": items["editorial_label"].to_numpy()})
df["verified"] = [list(final[d]) for d in df["doc_id"]]
assert len(df) == 300 and all(isinstance(v, list) and v for v in df["verified"])
r300 = pos.loc[df["doc_id"].astype(str)].to_numpy()
ok_sets = np.array([[LABELS.index(l) in [LABELS.index(x) for x in v] for l in LABELS] for v in df["verified"]])  # 300 x 17
y_ed3 = df["label"].map(LABELS.index).to_numpy()
out["audit300_audited"] = run("audit300", r300, lambda i: (lambda p, S=ok_sets[i]: S[np.arange(len(p)), p]))
out["audit300_editorial"] = run("audit300_ed", r300, lambda i: (lambda p, yy=y_ed3[i]: p == yy))

# (iii) MN-DS (human IPTC labels), site clusters
mk = (view.source.to_numpy() == "mnds")
rows_m = rows_all[mk]
out["mnds"] = run("mnds", rows_m, lambda i: (lambda p, yy=y_all[rows_m][i]: p == yy), view.cluster.to_numpy()[mk])

(ANALYSES_DIR / "ece_on_cleaner_labels.json").write_text(json.dumps(out, indent=1), encoding="utf8")
