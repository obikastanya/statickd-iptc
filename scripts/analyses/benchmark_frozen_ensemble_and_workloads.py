"""CPU benchmark session for the frozen-embedding ensemble and the matched teacher workload.

Measures the folded three-seed frozen-embedding ensemble next to StaticKD, and StaticKD on the teacher
workload, with the project's own benchmark code.

Every run is a fresh process of `python -m statickd.benchmark` with the thread environment of scripts/run_benchmarks.py
(thread limits set before the child starts; the child pins itself to logical CPU 0, or 0,10,12,14 for four threads).
Three repetitions in one session, interleaved:
  statickd            released StaticKD, protocol workload (latency 500, throughput 3,000 articles in batches of 64)
  frozen_ens          folded three-seed frozen-embedding ensemble (ANALYSES_DIR/frozen_ensemble_model), same workload
  statickd_w96b8      released StaticKD on the teacher workload (latency 100, throughput the first 96 articles in batches of 8)
  teacher_onnx_int8   ONNX int8 teacher, protocol workload (100 / 96 / batch 8)
  teacher             PyTorch fp32 teacher, protocol workload (100 / 96 / batch 8)
  statickd, frozen_ens with four threads
Usage (from the project root, after build_frozen_ensemble_model.py):
    python scripts/analyses/benchmark_frozen_ensemble_and_workloads.py
Output: ANALYSES_DIR/frozen_ensemble_and_workloads_cpu_benchmark.jsonl (one line per model, thread count and run).
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from run_benchmarks import thread_env  # noqa: E402
from statickd.paths import ANALYSES_DIR, FINAL_MODELS_DIR  # noqa: E402

OUT = ANALYSES_DIR / "frozen_ensemble_and_workloads_cpu_benchmark.jsonl"
STATIC = f"static:{FINAL_MODELS_DIR / 'statickd'}"
FROZEN = f"static:{ANALYSES_DIR / 'frozen_ensemble_model'}"
RUNS = [
    ("statickd", STATIC, 1, []),
    ("frozen_ens", FROZEN, 1, []),
    ("statickd_w96b8", STATIC, 1, ["--n-latency", "100", "--n-throughput", "96", "--batch-size", "8"]),
    ("teacher_onnx_int8", "teacher-onnx-int8", 1, []),
    ("teacher", "teacher-pytorch", 1, []),
    ("statickd", STATIC, 4, []),
    ("frozen_ens", FROZEN, 4, []),
]
OUT.parent.mkdir(parents=True, exist_ok=True)
for rep in (1, 2, 3):
    for name, spec, threads, extra in RUNS:
        print(f"== run {rep}: {name} ({threads} thread)", flush=True)
        env = thread_env(threads)
        env["HF_HUB_OFFLINE"] = "1"
        r = subprocess.run([sys.executable, "-m", "statickd.benchmark", "--model", spec, "--name", name,
                            "--threads", str(threads), "--run", str(rep), "--out", str(OUT), *extra], cwd=ROOT, env=env)
        print(f"   exit {r.returncode}", flush=True)
