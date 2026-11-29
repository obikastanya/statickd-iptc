"""Build the folded three-seed frozen-embedding ensemble as a deployable StaticKD model (for its CPU benchmark).

No training: statickd.student.ensemble() averages the stored fp16 tables of STUDENTS_DIR/frozen_s0..s2 exactly as
the released StaticKD averages full_s0..s2. Checks: (1) the same call on full_s0..s2 reproduces the released table
bit for bit (built in a temporary folder ANALYSES_DIR/ensemble_rebuild_check that is removed afterwards); (2) the
frozen ensemble reproduces the released test predictions of the ensemble (frozen_ens012).
Needs the trained students STUDENTS_DIR/full_s0..s2 and frozen_s0..s2, which are not part of the data record.

Usage (from the project root):
    python scripts/analyses/build_frozen_ensemble_model.py
Output: the model ANALYSES_DIR/frozen_ensemble_model/ and the checks ANALYSES_DIR/build_frozen_ensemble_model.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402

from statickd import evaluation as ev  # noqa: E402
from statickd.paths import ANALYSES_DIR, FINAL_MODELS_DIR, STUDENTS_DIR  # noqa: E402
from statickd.student import StaticKDModel, ensemble  # noqa: E402

RES = ANALYSES_DIR
S = STUDENTS_DIR
if not all((S / f"{c}_s{k}" / "model.npz").exists() for c in ("full", "frozen") for k in (0, 1, 2)):
    sys.exit("needs the trained students STUDENTS_DIR/full_s0..s2 and frozen_s0..s2, which are not in the data record")
out = {}
tmp = RES / "ensemble_rebuild_check"
ensemble([S / f"full_s{k}" for k in (0, 1, 2)], tmp)
a, b = np.load(tmp / "model.npz"), np.load(FINAL_MODELS_DIR / "statickd" / "model.npz")
out["released_reproduced"] = bool(np.array_equal(a["token_table"], b["token_table"]) and np.allclose(a["bias"], b["bias"]))
a.close()
b.close()
for f in tmp.iterdir():
    f.unlink()
tmp.rmdir()

dst = RES / "frozen_ensemble_model"
ensemble([S / f"frozen_s{k}" for k in (0, 1, 2)], dst)
m = StaticKDModel(dst)
out["size_mb"] = m.size_mb
out["num_parameters"] = m.num_parameters
out["table_shape"] = list(m.table.shape)
view = ev.eval_view("test")
texts = ev.eval_set("test")["text"].tolist()
L = np.concatenate([m.logits(texts[i:i + 256]) for i in range(0, len(texts), 256)])
stored = ev.load_logits("frozen_ens012", "test")
out["argmax_agreement_with_stored_predictions"] = float((L.argmax(1) == stored.argmax(1)).mean())
out["max_abs_logit_diff"] = float(np.abs(L - stored).max())
idx, y = view.index.to_numpy(), view.y.to_numpy()
out["test_macro_f1"] = float(ev.macro_f1(y, L[idx].argmax(1)))
(RES / "build_frozen_ensemble_model.json").write_text(json.dumps(out, indent=1), encoding="utf8")
print(json.dumps(out, indent=1))
