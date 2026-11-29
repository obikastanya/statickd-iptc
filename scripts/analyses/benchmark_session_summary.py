"""Medians and session-relative ratios of the CPU benchmark sessions (speed ratios and RAM of the paper).

Inputs (the measured sessions shipped in MEASUREMENTS_DIR, or the local files in ANALYSES_DIR when a benchmark
script was run again): frozen_ensemble_and_workloads_cpu_benchmark.jsonl (frozen-ensemble and matched-workload
session), reduced_precision_cpu_benchmark.jsonl (precision-matched session), CPU_BENCHMARK (main session),
sdstyle_cpu_benchmark.jsonl (Sparse-Distillation-style session, last three runs as in the paper; local file
sdstyle/cpu_benchmark.jsonl), cascade_components.jsonl. Ratios are computed from unrounded medians within one session.

Usage (from the project root):
    python scripts/analyses/benchmark_session_summary.py
Output: ANALYSES_DIR/benchmark_session_summary.json.
"""
import json
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from statickd.paths import ANALYSES_DIR, CPU_BENCHMARK, MEASUREMENTS_DIR, released_or_local  # noqa: E402

RES = ANALYSES_DIR


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf8") if l.strip()]


def measured(local: str, shipped: str | None = None) -> Path:
    """The local benchmark file when the session was run again, otherwise the shipped measurement."""
    return released_or_local(RES / local, MEASUREMENTS_DIR / (shipped or local))


def med(rows, model, threads, field="docs_per_sec"):
    v = [r[field] for r in rows if r["model"] == model and r["threads"] == threads and not r.get("profile")]
    return {"median": median(v), "runs": v, "min": min(v), "max": max(v)} if v else None


out = {}
frozen_runs = load(measured("frozen_ensemble_and_workloads_cpu_benchmark.jsonl"))
s = {}
for m in ("statickd", "frozen_ens", "statickd_w96b8", "teacher_onnx_int8", "teacher"):
    s[m] = {f: med(frozen_runs, m, 1, f) for f in ("docs_per_sec", "latency_ms_p50", "latency_ms_p95", "rss_model_mb", "size_mb")}
for m in ("statickd", "frozen_ens"):
    s[m]["docs_per_sec_4c"] = med(frozen_runs, m, 4)
    s[m]["rss_model_mb_4c"] = med(frozen_runs, m, 4, "rss_model_mb")
T = lambda m: s[m]["docs_per_sec"]["median"]  # noqa: E731
s["ratios"] = {
    "frozen_over_statickd_1c": T("frozen_ens") / T("statickd"),
    "frozen_over_statickd_4c": s["frozen_ens"]["docs_per_sec_4c"]["median"] / s["statickd"]["docs_per_sec_4c"]["median"],
    "statickd_protocol_over_int8": T("statickd") / T("teacher_onnx_int8"),
    "statickd_w96_over_int8": T("statickd_w96b8") / T("teacher_onnx_int8"),
    "statickd_protocol_over_pytorch": T("statickd") / T("teacher"),
    "statickd_w96_over_pytorch": T("statickd_w96b8") / T("teacher"),
    "w96_over_protocol_statickd": T("statickd_w96b8") / T("statickd"),
    "frozen_ram_minus_statickd": s["frozen_ens"]["rss_model_mb"]["median"] - s["statickd"]["rss_model_mb"]["median"],
}
# per repetition (pairs measured in the same repetition)
s["per_run"] = {}
for rep in (1, 2, 3):
    g = {r["model"]: r["docs_per_sec"] for r in frozen_runs if r["run"] == rep and r["threads"] == 1}
    if {"statickd", "statickd_w96b8", "teacher_onnx_int8", "teacher", "frozen_ens"} <= set(g):
        s["per_run"][rep] = {"w96_over_int8": g["statickd_w96b8"] / g["teacher_onnx_int8"],
                             "protocol_over_int8": g["statickd"] / g["teacher_onnx_int8"],
                             "w96_over_pytorch": g["statickd_w96b8"] / g["teacher"],
                             "frozen_over_statickd": g["frozen_ens"] / g["statickd"]}
out["frozen_ensemble_session"] = s

# main session (CPU_BENCHMARK) for reference
main = load(CPU_BENCHMARK)
mm = {m: med(main, m, 1)["median"] for m in ("statickd", "teacher_onnx_int8", "teacher", "model2vec_clf", "minilm_kd", "distilmbert_kd")}
out["main_session"] = {"medians_1c": mm, "statickd_over_int8": mm["statickd"] / mm["teacher_onnx_int8"],
                       "statickd_over_pytorch": mm["statickd"] / mm["teacher"],
                       "statickd_range_1c": [min(med(main, "statickd", 1)["runs"]), max(med(main, "statickd", 1)["runs"])]}
# matched-workload ratio transferred to the main session: main StaticKD x (w96/protocol ratio of the frozen-ensemble session)
out["main_session"]["statickd_w96_scaled_over_int8"] = mm["statickd"] * s["ratios"]["w96_over_protocol_statickd"] / mm["teacher_onnx_int8"]

# precision-matched session
precision_runs = load(measured("reduced_precision_cpu_benchmark.jsonl"))
p = {}
for m in ("statickd", "model2vec_clf", "model2vec_clf_fp16", "model2vec_clf_int8", "m2v_lin_nonorm_folded"):
    p[m] = {"docs_per_sec": med(precision_runs, m, 1), "docs_per_sec_4c": med(precision_runs, m, 4),
            "latency_ms_p50": med(precision_runs, m, 1, "latency_ms_p50"),
            "latency_ms_p95": med(precision_runs, m, 1, "latency_ms_p95"),
            "rss_model_mb": med(precision_runs, m, 1, "rss_model_mb"), "size_mb": med(precision_runs, m, 1, "size_mb")}
p["ratios_over_statickd_1c"] = {m: p[m]["docs_per_sec"]["median"] / p["statickd"]["docs_per_sec"]["median"]
                                for m in ("model2vec_clf", "model2vec_clf_fp16", "model2vec_clf_int8", "m2v_lin_nonorm_folded")}
out["reduced_precision_session"] = p

# Sparse-Distillation-style session (last three runs as in the paper) and cascade session: StaticKD medians
sdstyle_runs = load(measured("sdstyle/cpu_benchmark.jsonl", "sdstyle_cpu_benchmark.jsonl"))
sdstyle_last = sdstyle_runs[6:]  # the first 6 records are a preliminary run that the paper does not use
out["sdstyle_session_statickd_1c"] = med(sdstyle_last, "statickd", 1)
cc = load(measured("cascade_components.jsonl"))
out["cascade_session_records"] = [{k: r.get(k) for k in ("model", "threads", "docs_per_sec")} for r in cc]
RES.mkdir(parents=True, exist_ok=True)
(RES / "benchmark_session_summary.json").write_text(json.dumps(out, indent=1), encoding="utf8")
print(json.dumps(out, indent=1))
