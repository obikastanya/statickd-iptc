"""Forest plot of the model comparisons (Fig. 4 of the paper) with the model-comparison family of 18 paired tests.

Same plot function as the main analysis (statickd.viz.forest). Data: deltas, 95% intervals and 90% intervals of
holm_families_and_bootstrap_checks.json (unstratified, B = 2,000, seed 0); filled markers = Holm p < 0.05 over the
18 paired tests (holm_families_by_research_question.json). Rows: every model except the two fastText models trained
on GPT-4o labels.

Usage (from the project root):
    python scripts/analyses/fig_sig_forest.py
Output: ANALYSES_DIR/figures/fig_sig_forest.pdf and fig_sig_forest.png.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from statickd import analysis as an  # noqa: E402
from statickd import viz  # noqa: E402
from statickd.paths import ANALYSES_DIR  # noqa: E402

RES = ANALYSES_DIR
FIG_DIR = ANALYSES_DIR / "figures"
checks = json.loads((RES / "holm_families_and_bootstrap_checks.json").read_text(encoding="utf8"))
families = checks["families"]["unstratified"]["present"]["families"]
fam = json.loads((RES / "holm_families_by_research_question.json").read_text(encoding="utf8"))["unstratified_B2000"]["SIG_model_18"]["rows"]
rows = {**families["SIG_main_14"]["rows"], **families["SIG_variants_4"]["rows"]}
order = ["teacher", "teacher_onnx_int8", "distilmbert_kd", "minilm_kd", "statickd_compact", "ft_kd_subword_q",
         "ft_kd_subword", "ft_kd_word", "tfidf_svm_kd", "model2vec_clf", "sdstyle_small", "sdstyle_large",
         "frozen_ens", "m2v_lin_ens", "minilm_kd_len512", "distilmbert_kd_len512"]
names = {**{m: an.MODELS[m][0] for m in order if m in an.MODELS},
         "frozen_ens": "StaticKD, frozen embeddings", "m2v_lin_ens": "Model2Vec, linear head, folded",
         "minilm_kd_len512": "MiniLM-L6 + KD, 512 tokens", "distilmbert_kd_len512": "DistilmBERT + KD, 512 tokens"}
f_rows = [(names[m], rows[m]["delta"], tuple(rows[m]["ci95"]), tuple(rows[m]["tost"]["ci90"]), fam[m]["holm"] < 0.05)
          for m in order]
viz.apply_style()
fig, ax = plt.subplots(figsize=(3.5, 4.3))
viz.forest(ax, *zip(*f_rows), margin=0.01, xlabel=r"$\Delta$ test macro-F1 (StaticKD $-$ model)", breaks=(2, 4, 5, 12))
FIG_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG_DIR / "fig_sig_forest.pdf")
fig.savefig(FIG_DIR / "fig_sig_forest.png")
print([(r[0], round(r[1], 3), r[4]) for r in f_rows])
