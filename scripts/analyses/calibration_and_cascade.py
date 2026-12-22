"""Calibration of StaticKD and the cascade with the 8-bit teacher (Tables 10 and S13).

* Expected calibration error (15 bins) of StaticKD, Stage 1, and the teacher on five sets.
* Coverage and accuracy when predictions below a confidence threshold are left out.
* Cascade: StaticKD decides an article when its highest probability reaches the threshold, and the 8-bit teacher decides
  the others. The threshold is the smallest value of the grid 0.5 to 0.9 whose development macro-F1 is at least that of
  the teacher. If no value reaches it, the value with the highest development macro-F1 is taken. The throughput is
  1 / (1 / r_S + (1 - s) / r_T), with the one-core speeds of the benchmark and the share s decided by StaticKD.

Usage (from the project root): python scripts/analyses/calibration_and_cascade.py
Output: results/analyses/calibration_and_cascade.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from statickd import comparisons as cmp  # noqa: E402
from statickd import evaluation as ev  # noqa: E402
from statickd.config import NUM_LABELS  # noqa: E402
from statickd.data import softmax  # noqa: E402
from statickd.paths import CPU_BENCHMARK  # noqa: E402

THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
MODELS = (cmp.STATICKD, cmp.STAGE1, cmp.TEACHER)
SETS = {"test": "Test (mixed labels)", "dev": "Development (GPT-4o labels)", "audit": "Article-level audit (checked labels)",
        "double_annotation": "Blind double annotation (human labels)", "mnds": "MN-DS (human IPTC labels)"}


def calibration_error(probabilities: np.ndarray, correct_topics: np.ndarray, n_bins: int = 15) -> float:
    """ECE of the highest probability; correct_topics[article, topic] allows more than one correct topic."""
    confidence, predicted = probabilities.max(1), probabilities.argmax(1)
    hit = correct_topics[np.arange(len(predicted)), predicted]
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    return float(sum((bins == b).mean() * abs(hit[bins == b].mean() - confidence[bins == b].mean()) for b in np.unique(bins)))


def calibration() -> dict:
    view, checked = ev.eval_view("test"), cmp.checked_label_sets()
    one = lambda y: np.eye(NUM_LABELS, dtype=bool)[y]  # noqa: E731
    mnds = np.flatnonzero(view["source"] == "mnds")
    y, clusters = view["y"].to_numpy(), view["cluster"].to_numpy()
    sets = {"test": ("test", np.arange(len(y)), one(y), clusters),
            "dev": ("dev", np.arange(len(ev.eval_view("dev"))), one(ev.eval_view("dev")["y"].to_numpy()), None),
            "audit": ("test", *checked["audit_checked"], None), "double_annotation": ("test", *checked["double_annotation_human"], None),
            "mnds": ("test", mnds, one(y[mnds]), clusters[mnds])}
    out = {}
    for name, (set_name, rows, correct, groups) in sets.items():
        p = {m: softmax(ev.logits_view(m, set_name))[rows] for m in MODELS}
        values = {m: np.empty(cmp.B) for m in MODELS}
        for b, i in enumerate(ev.bootstrap_samples(len(rows), groups, cmp.B, 0)):
            for m in MODELS:
                values[m][b] = calibration_error(p[m][i], correct[i])
        full = {m: calibration_error(p[m], correct) for m in MODELS}
        out[name] = {"n": len(rows), **{m: {"ece": full[m], "ci95": cmp.interval(values[m][:cmp.N_CI])} for m in MODELS},
                     "statickd - teacher": cmp.compare(values[cmp.STATICKD] - values[cmp.TEACHER], full[cmp.STATICKD] - full[cmp.TEACHER], cmp.N_CI)}
    return out


def coverage() -> dict:
    y = cmp.reference("test")[0]
    out = {}
    for m in (cmp.STATICKD, cmp.TEACHER, "minilm_l6_kd"):
        p = softmax(ev.logits_view(m, "test"))
        hit = p.argmax(1) == y
        out[m] = {str(t): {"coverage": float((p.max(1) >= t).mean()), "accuracy": float(hit[p.max(1) >= t].mean())}
                  for t in (0.0, 0.5, 0.7, 0.9)}
    return out


def one_core_speed(model: str) -> float:
    """Median one-core throughput over the main benchmark sessions, or over the additional ones."""
    rows = [json.loads(line) for line in CPU_BENCHMARK.read_text(encoding="utf8").splitlines() if line.strip()]
    rows = [r for r in rows if r["model"] == model and r["threads"] == 1]
    for sessions in ("main", "additional"):
        speeds = [r["docs_per_sec"] for r in rows if r["session"].startswith(sessions)]
        if speeds:
            return float(np.median(speeds))
    raise ValueError(f"no measurement of {model}")


def cascade(set_name: str, threshold: float):
    """Predictions of the cascade, the articles decided by StaticKD, and the StaticKD predictions."""
    p = softmax(ev.logits_view(cmp.STATICKD, set_name))
    decided = p.max(1) >= threshold
    return np.where(decided, p.argmax(1), ev.pred_view(cmp.TEACHER_8BIT, set_name)), decided, p.argmax(1)


def cascade_results() -> dict:
    y_dev = cmp.reference("dev")[0]
    y, clusters = cmp.reference("test")
    teacher_dev = cmp.score(cmp.TEACHER_8BIT, "dev")
    dev = {t: ev.macro_f1(y_dev, cascade("dev", t)[0]) for t in THRESHOLDS}
    reached = [t for t in THRESHOLDS if dev[t] >= teacher_dev]
    chosen = min(reached) if reached else max(THRESHOLDS, key=lambda t: (dev[t], -t))
    fast, slow = one_core_speed(cmp.STATICKD), one_core_speed(cmp.TEACHER_8BIT)
    test = {}
    for t in (0.0, *THRESHOLDS):
        p, decided, own = cascade("test", t)
        s = float(decided.mean())
        test[str(t)] = {"share": s, "accuracy_on_share": cmp.accuracy(y[decided], own[decided]), "macro_f1": ev.macro_f1(y, p),
                        "accuracy": cmp.accuracy(y, p), "articles_per_second": 1 / (1 / fast + (1 - s) / slow)}
    teacher = ev.pred_view(cmp.TEACHER_8BIT, "test")
    full, values = cmp.resampled({"cascade": cascade("test", chosen)[0], "teacher": teacher}, y, clusters)
    return {"dev_teacher": teacher_dev, "dev_cascade": {str(t): v for t, v in dev.items()}, "chosen_threshold": chosen, "test": test,
            "teacher": {"macro_f1": full["teacher"], "accuracy": cmp.accuracy(y, teacher), "articles_per_second": slow},
            "speedup": test[str(chosen)]["articles_per_second"] / slow,
            "cascade - teacher": cmp.compare(values["cascade"] - values["teacher"], full["cascade"] - full["teacher"], cmp.N_CI),
            "equal_to_released_cascade": bool((cascade("test", 0.9)[0] == ev.pred_view("cascade_theta_0_9", "test")).all())}


def run() -> dict:
    return {"calibration": calibration(), "coverage": coverage(), "cascade": cascade_results()}


def tables(res: dict) -> dict[str, pd.DataFrame]:
    ci = lambda r: f"{r['ece']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]"  # noqa: E731
    ece = pd.DataFrame([{"set": f"{SETS[s]}, n = {r['n']:,}", **{cmp.NAMES[m]: ci(r[m]) for m in MODELS},
                         "StaticKD - teacher": cmp.text(r["statickd - teacher"]), "p": r["statickd - teacher"]["p"]}
                        for s, r in res["calibration"].items()]).set_index("set").round(4)
    cov = pd.DataFrame({(cmp.NAMES[m], k): {t: v[k] for t, v in r.items()} for m, r in res["coverage"].items() for k in ("coverage", "accuracy")})
    c = res["cascade"]
    cas = pd.DataFrame(c["test"]).T
    cas["dev macro-F1"] = pd.Series(c["dev_cascade"])
    cas.loc["teacher only"] = {**c["teacher"], "share": 0.0, "dev macro-F1": c["dev_teacher"]}
    cas.index = [f"{i} (chosen)" if i == str(c["chosen_threshold"]) else i for i in cas.index]
    return {"calibration": ece, "coverage": cov.round(3), "cascade": cas.round(3)}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    result = run()
    cmp.publish("calibration_and_cascade", result, tables(result))
    c = result["cascade"]
    print(f"cascade - teacher {cmp.text(c['cascade - teacher'], 4)}, TOST p = {c['cascade - teacher']['tost_p']:.4f}, "
          f"{c['speedup']:.1f} times the throughput of the teacher")
