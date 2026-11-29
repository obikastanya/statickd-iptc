"""Reduced-precision baselines, diagnostic: why does MiniLM-L6 + KD lose accuracy under quantize_dynamic?

The teacher-style setting (per_channel, reduce_range, QInt8 weights, all quantizable ops incl. the embedding Gather)
drops MiniLM-L6 + KD from 0.783 to 0.535 dev macro-F1, while DistilmBERT keeps its score. This script quantizes
MiniLM with a few alternative settings, scores them on dev (1,000 docs), and evaluates the best one that differs from
the teacher setting on the test set as an extra (clearly labelled) row. Nothing in models/baselines is changed.

Needs the baseline model BASELINES_DIR/minilm_kd_t1, which is not part of the released data record (the record has
the predictions of the ONNX fp32 model and of the variant that is best on dev).

Usage (from the project root, after reduced_precision_variants.py):
    python scripts/analyses/minilm_int8_diagnostic.py
Output: ADDITIONAL_MODELS_DIR/minilm_kd_int8_<variant>/, ANALYSES_DIR/reduced_precision_predictions/minilm_kd_int8_<variant>__<set>.npz,
        ANALYSES_DIR/minilm_int8_diagnostic.json.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analyses"))

import numpy as np  # noqa: E402

from statickd import evaluation as ev  # noqa: E402
from statickd.baselines import dir_size_mb  # noqa: E402
from statickd.paths import ADDITIONAL_MODELS_DIR, ANALYSES_DIR, BASELINES_DIR  # noqa: E402

from reduced_precision_variants import OUT_JSON as VARIANTS_JSON, onnx_logits, save, summary  # noqa: E402

SRC = BASELINES_DIR / "minilm_kd_t1"
OUT = ANALYSES_DIR / "minilm_int8_diagnostic.json"
VARIANTS = {
    "matmul_pc_rr": dict(op_types_to_quantize=["MatMul"], per_channel=True, reduce_range=True),
    "all_tensor": dict(per_channel=False, reduce_range=False),
    "matmul_tensor": dict(op_types_to_quantize=["MatMul"], per_channel=False, reduce_range=False),
    "gather_only_pc_rr": dict(op_types_to_quantize=["Gather"], per_channel=True, reduce_range=True),
}


def main() -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    res = {"teacher_setting_dev": json.loads(VARIANTS_JSON.read_text())["transformers_onnx_int8"]["minilm_kd"]["dev"]}
    texts = ev.eval_set("dev")["text"].tolist()
    fp32 = ev.load_logits("minilm_kd_onnx_fp32", "dev")
    for name, kw in VARIANTS.items():
        dst = ADDITIONAL_MODELS_DIR / f"minilm_kd_int8_{name}"
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "train_meta.json", "special_tokens_map.json"):
            if (SRC / f).exists():
                shutil.copy2(SRC / f, dst / f)
        quantize_dynamic(str(SRC / "model.onnx"), str(dst / "model.onnx"), weight_type=QuantType.QInt8,
                         extra_options={"EnableSubgraph": True, "MatMulConstBOnly": True}, **kw)
        t0 = time.time()
        L = onnx_logits(dst, "model.onnx", texts, 256)
        save(f"minilm_kd_int8_{name}", "dev", L)
        res[name] = {"settings": {k: v for k, v in kw.items()}, "onnx_mb": round(dir_size_mb(dst / "model.onnx"), 2),
                     "dev": {**summary("x", L, "dev"), "argmax_changes_vs_onnx_fp32": int((L.argmax(1) != fp32.argmax(1)).sum()),
                             "seconds": round(time.time() - t0, 1)}}
        print(name, res[name], flush=True)
        OUT.write_text(json.dumps(res, indent=1))
    # best alternative on dev -> test
    best = max(VARIANTS, key=lambda n: res[n]["dev"]["macro_f1"])
    texts_t = ev.eval_set("test")["text"].tolist()
    dst = ADDITIONAL_MODELS_DIR / f"minilm_kd_int8_{best}"
    t0 = time.time()
    L = onnx_logits(dst, "model.onnx", texts_t, 256)
    save(f"minilm_kd_int8_{best}", "test", L)
    f32t = ev.load_logits("minilm_kd_onnx_fp32", "test")
    res["best_on_dev"] = best
    res["best_test"] = {**summary("x", L, "test"), "argmax_changes_vs_onnx_fp32": int((L.argmax(1) != f32t.argmax(1)).sum()),
                        "n": len(L), "seconds": round(time.time() - t0, 1)}
    print("best", best, res["best_test"], flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
