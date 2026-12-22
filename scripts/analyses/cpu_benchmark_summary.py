"""Speed, memory, and file size on the CPU (Table 9), from the stored measurements in results/measurements/.

Every value is the median of three sessions. Models measured in the main sessions keep the median of those sessions. For
the others, the speed of StaticKD relative to the model is the ratio of the two medians within the additional sessions.
The 16-bit and 8-bit models and the SD-style models were measured in separate sessions together with Stage 1, so their
ratio is taken through Stage 1. The first SD-style session was measured twice, and its second measurement is used. The
matched workload runs StaticKD on the articles and batches of the teacher.

Usage (from the project root): python scripts/analyses/cpu_benchmark_summary.py
Output: results/analyses/cpu_benchmark_summary.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import json  # noqa: E402
from collections import defaultdict  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from statickd import comparisons as cmp  # noqa: E402
from statickd.paths import CPU_BENCHMARK, CPU_PROFILE  # noqa: E402

FIELDS = {"latency_ms_p50": "latency (ms)", "latency_ms_p95": "latency, 95th percentile (ms)", "docs_per_sec": "articles/s, 1 core",
          "rss_model_mb": "memory (MiB)", "size_mb": "file (MiB)"}
NAMES = {**cmp.NAMES, "model2vec_classifier_kd_fp16": "Model2Vec classifier + KD, 16-bit",
         "model2vec_classifier_kd_int8": "Model2Vec classifier + KD, 8-bit", "minilm_l6_kd_onnx_int8": "MiniLM-L6 + KD, 8-bit",
         "distilmbert_kd_onnx_int8": "DistilmBERT + KD, 8-bit", "stage2_250000": "StaticKD with 250,000 pieces",
         "statickd_frozen_embeddings": "StaticKD with frozen embeddings", "frequency_pruning_335441": "StaticKD with frequency pruning in Stage 2"}


def read(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines() if line.strip()]


def kind(session: str) -> str:
    return session.rsplit("_", 1)[0]


def run() -> dict:
    # one measurement per session, model, and core count: a repeated one replaces the first
    rows = list({(r["session"], r["model"], r["threads"]): r for r in read(CPU_BENCHMARK)}.values())
    speed = {(r["session"], r["model"], r["threads"]): r["docs_per_sec"] for r in rows}
    groups = defaultdict(list)
    for r in rows:
        groups[r["model"], r["threads"]].append(r)
    median = lambda rs, field: float(np.median([r[field] for r in rs]))  # noqa: E731

    def used(model: str, threads: int) -> list[dict]:
        rs = groups.get((model, threads), [])
        for sessions in ("main", "additional"):
            if chosen := [r for r in rs if kind(r["session"]) == sessions]:
                return chosen
        return rs

    out = {"models": {}, "matched_workload": {}, "profile": {}}
    reference = median(used(cmp.STATICKD, 1), "docs_per_sec")
    through_stage1 = reference / median(used(cmp.STAGE1, 1), "docs_per_sec")
    for model in sorted({m for m, _ in groups}):
        if model.endswith("_teacher_workload") or not used(model, 1):
            continue
        rs, four = used(model, 1), used(model, 4)
        kinds = {kind(r["session"]) for r in rs}
        own = median(rs, "docs_per_sec")
        if "main" in kinds:
            relative = reference / own
        elif "additional" in kinds:
            anchor = [v for (s, m, t), v in speed.items() if kind(s) == "additional" and m == cmp.STATICKD and t == 1]
            relative = float(np.median(anchor)) / own
        else:
            anchor = [v for (s, m, t), v in speed.items() if kind(s) in kinds and m == cmp.STAGE1 and t == 1]
            relative = float(np.median(anchor)) / own * through_stage1
        out["models"][model] = {**{f: median(rs, f) for f in FIELDS}, "docs_per_sec_4_cores": median(four, "docs_per_sec") if four else None,
                                "speed_of_statickd_relative_to_model": relative, "sessions": len(rs)}

    sessions = sorted({s for s, _, _ in speed if kind(s) == "additional"})
    for teacher in (cmp.TEACHER_8BIT, cmp.TEACHER):
        ratios = [speed[s, "statickd_teacher_workload", 1] / speed[s, teacher, 1] for s in sessions]
        out["matched_workload"][teacher] = float(np.median(ratios))
    deviation = {}
    for (m, t), rs in groups.items():
        rs = [r for r in rs if kind(r["session"]) in ("main", "additional")]
        if t == 1 and rs:
            deviation[m] = max(abs(r["docs_per_sec"] / median(rs, "docs_per_sec") - 1) for r in rs)
    out["largest_deviation_from_median"] = {"value": max(deviation.values()), "model": max(deviation, key=deviation.get)}
    for model in (cmp.STATICKD, cmp.STAGE1):
        rs = [r for r in read(CPU_PROFILE) if r["model"] == model]
        out["profile"][model] = {k: median(rs, k) for k in ("tokenize_share", "pool_docs_per_sec", "tokenize_docs_per_sec", "mean_tokens")}
    memory = {m: r["rss_model_mb"] for m, r in out["models"].items()}
    out["memory_saving"] = {m: 1 - memory[cmp.STATICKD] / memory[m] for m in ("model2vec_classifier_kd", "model2vec_classifier_kd_fp16", "model2vec_classifier_kd_int8")}
    out["speedup_of_8_bit_transformers"] = {}
    for m in ("minilm_l6_kd", "distilmbert_kd"):
        rs = {x: median([r for r in groups[x, 1] if kind(r["session"]) == "reduced_precision"] or used(x, 1), "docs_per_sec") for x in (m, f"{m}_onnx_int8")}
        out["speedup_of_8_bit_transformers"][m] = rs[f"{m}_onnx_int8"] / rs[m]
    return out


def tables(res: dict) -> dict[str, pd.DataFrame]:
    order = [m for m in NAMES if m in res["models"]]
    rows = [{"model": NAMES[m], **{label: res["models"][m][f] for f, label in FIELDS.items()},
             "articles/s, 4 cores": res["models"][m]["docs_per_sec_4_cores"],
             "StaticKD relative to model": res["models"][m]["speed_of_statickd_relative_to_model"]} for m in order]
    return {"efficiency": pd.DataFrame(rows).set_index("model").round(3)}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    result = run()
    cmp.publish("cpu_benchmark_summary", result, tables(result))
    for key in ("matched_workload", "largest_deviation_from_median", "profile", "memory_saving", "speedup_of_8_bit_transformers"):
        print(key, result[key])
