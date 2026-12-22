"""CPU benchmark of the paper (Table 9): every measurement runs in a fresh process, pinned to performance cores.

One call measures one session. The paper uses three repetitions of each session type on an otherwise idle machine:

    main               StaticKD, Stage 1, frequency pruning, and the main baselines
    additional         the remaining models and the 4-core measurements, and StaticKD on the workload of the teacher
    reduced_precision  the 16-bit and 8-bit baselines, together with Stage 1
    sd_style           the SD-style models, together with Stage 1
    size_curve         memory of the tables with 150,000 to 450,000 pieces (one repetition, small workload)

The models must exist locally. StaticKD and Stage 1 are read from the data record when they were not built locally. The
script prints the missing models and skips them. The measured values of the paper are in results/measurements/.

Usage (from the project root): python scripts/run_benchmarks.py --session main --repetition 1 [--only statickd stage1]
Output: results/final/{cpu_benchmark,cpu_profile,size_curve_memory}.jsonl
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from statickd.config import FINAL_DIR  # noqa: E402
from statickd.paths import (ADDITIONAL_MODELS_DIR, BASELINES_DIR, SDSTYLE_MODELS_DIR, STAGE1_MODEL,  # noqa: E402
                            STATICKD_MODEL, VARIANTS_DIR)

# public model name -> model spec of statickd.baselines.load_predictor
MODELS = {
    "statickd": f"static:{STATICKD_MODEL}",
    "stage1": f"static:{STAGE1_MODEL}",
    "stage2_250000": f"static:{VARIANTS_DIR / 'stage2_250000'}",
    "frequency_pruning_335441": f"static:{VARIANTS_DIR / 'frequency_pruning_335441'}",
    "statickd_frozen_embeddings": f"static:{VARIANTS_DIR / 'statickd_frozen_embeddings'}",
    "teacher_xlmr_large": "teacher-pytorch",
    "teacher_xlmr_large_onnx_int8": "teacher-onnx-int8",
    "minilm_l6_kd": f"onnx:{BASELINES_DIR / 'minilm_kd_t1'}",
    "minilm_l6_kd_512_tokens": f"onnx:{BASELINES_DIR / 'minilm_kd_t1_len512'}",
    "minilm_l6_kd_onnx_int8": f"onnx:{ADDITIONAL_MODELS_DIR / 'minilm_kd_int8'}",
    "distilmbert_kd": f"onnx:{BASELINES_DIR / 'distilmbert_kd'}",
    "distilmbert_kd_512_tokens": f"onnx:{BASELINES_DIR / 'distilmbert_kd_len512'}",
    "distilmbert_kd_onnx_int8": f"onnx:{ADDITIONAL_MODELS_DIR / 'distilmbert_kd_int8'}",
    "model2vec_classifier_kd": f"model2vec:{BASELINES_DIR / 'model2vec_clf'}",
    "model2vec_classifier_kd_fp16": f"model2vec:{ADDITIONAL_MODELS_DIR / 'model2vec_clf_fp16'}",
    "model2vec_classifier_kd_int8": f"model2vec:{ADDITIONAL_MODELS_DIR / 'model2vec_clf_int8'}",
    "tfidf_svm_kd": f"tfidf:{BASELINES_DIR / 'tfidf_svm_kd.joblib'}",
    "fasttext_kd_subword": f"fasttext:{BASELINES_DIR / 'ft_kd_subword.bin'}",
    "fasttext_kd_subword_quantized": f"fasttext:{BASELINES_DIR / 'ft_kd_subword_q.ftz'}",
    "sdstyle_kd_0_13b_seed0": f"sdstyle:{SDSTYLE_MODELS_DIR / 'sdstyle_small_s0'}",
    "sdstyle_kd_0_27b_seed0": f"sdstyle:{SDSTYLE_MODELS_DIR / 'sdstyle_large_s0'}",
}
SIZES = [f"{m}_{n}" for m in ("stage2", "frequency_pruning_absorption", "frequency_pruning")
         for n in (450_000, 400_000, 335_441, 300_000, 250_000, 200_000, 150_000) if (m, n) != ("stage2", 335_441)]
REDUCED = ["stage1", "model2vec_classifier_kd", "model2vec_classifier_kd_fp16", "model2vec_classifier_kd_int8", "minilm_l6_kd",
           "minilm_l6_kd_onnx_int8", "distilmbert_kd", "distilmbert_kd_onnx_int8"]
SD_STYLE = ["stage1", "sdstyle_kd_0_13b_seed0", "sdstyle_kd_0_27b_seed0"]
# session -> {number of cores: models}
SESSIONS = {
    "main": {1: ["statickd", "stage2_250000", "stage1", "frequency_pruning_335441", "model2vec_classifier_kd",
                 "fasttext_kd_subword_quantized", "minilm_l6_kd", "minilm_l6_kd_512_tokens", "distilmbert_kd",
                 "distilmbert_kd_512_tokens", "teacher_xlmr_large_onnx_int8"],
             4: ["statickd", "stage1", "minilm_l6_kd_512_tokens", "distilmbert_kd_512_tokens"]},
    "additional": {1: ["statickd", "stage1", "statickd_frozen_embeddings", "fasttext_kd_subword", "tfidf_svm_kd",
                       "teacher_xlmr_large_onnx_int8", "teacher_xlmr_large"],
                   4: ["statickd_frozen_embeddings", "frequency_pruning_335441", "stage2_250000", "model2vec_classifier_kd",
                       "fasttext_kd_subword_quantized", "fasttext_kd_subword", "tfidf_svm_kd", "minilm_l6_kd", "distilmbert_kd",
                       "teacher_xlmr_large_onnx_int8", "teacher_xlmr_large"]},
    "reduced_precision": {1: REDUCED, 4: REDUCED},
    "sd_style": {1: SD_STYLE, 4: SD_STYLE},
    "size_curve": {1: ["stage1", "statickd", *SIZES]},
}
TEACHER_WORKLOAD = ["--n-latency", "100", "--n-throughput", "96", "--batch-size", "8"]


def thread_env(threads: int) -> dict:
    """Thread limits must be in the environment before the child starts: `python -m statickd.benchmark`
    imports the statickd package (and NumPy/OpenBLAS) before benchmark.py can set them, and an OpenBLAS
    pool sized for all logical CPUs on one pinned core makes batched matrix products ~1000x slower."""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "TOKENIZERS_PARALLELISM": "true" if threads > 1 else "false"}
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
        env[var] = str(threads)
    return env


def spec_of(model: str) -> str:
    return MODELS.get(model) or f"static:{VARIANTS_DIR / model}"


def measure(model: str, name: str, threads: int, session: str, options=()) -> None:
    spec = spec_of(model)
    path = spec.partition(":")[2]
    if path and not Path(path).exists():
        print(f"== {name}: skipped, {path} does not exist", flush=True)
        return
    print(f"== {name} ({threads} core{'s' if threads > 1 else ''})", flush=True)
    subprocess.run([sys.executable, "-m", "statickd.benchmark", "--model", spec, "--name", name, "--threads", str(threads),
                    "--session", session, *options], cwd=ROOT, env=thread_env(threads), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", choices=SESSIONS, required=True)
    parser.add_argument("--repetition", type=int, default=1, help="1, 2, or 3")
    parser.add_argument("--only", nargs="*", help="measure only these models")
    args = parser.parse_args()
    chosen = lambda m: not args.only or m in args.only  # noqa: E731
    session = args.session if args.session == "size_curve" else f"{args.session}_{args.repetition}"
    options = (["--n-latency", "20", "--n-throughput", "128", "--out", str(FINAL_DIR / "size_curve_memory.jsonl")]
               if args.session == "size_curve" else [])
    for threads, models in SESSIONS[args.session].items():
        for model in filter(chosen, models):
            measure(model, model, threads, session, options)
    if args.session == "main":              # time of the tokenizer and of the table
        for model in filter(chosen, ("statickd", "stage1")):
            measure(model, model, 1, session, ["--profile"])
    if args.session == "additional":        # same articles and batches as the teacher
        for model in filter(chosen, ("statickd", "stage1")):
            measure(model, f"{model}_teacher_workload", 1, session, TEACHER_WORKLOAD)


if __name__ == "__main__":
    main()
