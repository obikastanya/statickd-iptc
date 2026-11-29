"""Accuracy-speed-memory trade-off figure of the paper (fig_tradeoff_memory): test macro-F1 against single-core
throughput (a) and model RAM (b).

  * Point estimates are read unrounded from PAPER_NUMBERS (written by the notebook, so run the notebook first) and
    benchmark_session_summary.json, or computed from the released test predictions, so that points do not tie
    through rounding.
  * Besides the models of the main benchmark, the figure shows the frozen-embedding ensemble (frozen-ensemble
    session, benchmark_session_summary.json) and the Model2Vec classifier stored in fp16 and int8 (reduced-precision
    session).
  * Every point measured in a separate session (these three and the two Sparse-Distillation-style baselines) is drawn
    with an open marker. Its single-core throughput is its ratio to StaticKD in the same session times the
    539.133 articles/s of StaticKD in the main benchmark. RAM is taken as measured.
  * The fp32 Model2Vec classifier is drawn above StaticKD, which it almost covers in panel (a).
  * The three-objective frontier (macro-F1 up, throughput up, RAM down) is computed over all points; the script also
    prints the frontier with file size as the third objective. Dashed lines are the two-objective frontiers.

Usage (from the project root):
    python scripts/analyses/fig_tradeoff_memory.py
Output: ANALYSES_DIR/figures/fig_tradeoff_memory.pdf and fig_tradeoff_memory.png.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

from statickd import evaluation as ev  # noqa: E402
from statickd import viz  # noqa: E402
from statickd.paths import ANALYSES_DIR, PAPER_NUMBERS  # noqa: E402

OUT = ANALYSES_DIR / "figures"
J = lambda p: json.loads(Path(p).read_text(encoding="utf8"))  # noqa: E731

NAMES = {
    "teacher": "Teacher XLM-R-large", "teacher_onnx_int8": "Teacher XLM-R-large, ONNX int8",
    "distilmbert_kd": "DistilmBERT + KD", "minilm_kd": "MiniLM-L6 + KD", "statickd": "StaticKD",
    "statickd_compact": "StaticKD-compact", "ft_kd_subword_q": "fastText + KD, subword, quantized",
    "ft_kd_subword": "fastText + KD, subword", "tfidf_svm_kd": "TF-IDF + SVM + KD",
    "model2vec_clf": "Model2Vec classifier + KD", "sdstyle_small": "SD-style + KD, 0.13B",
    "sdstyle_large": "SD-style + KD, 0.27B", "frozen_ens": "StaticKD, frozen embeddings",
    "model2vec_clf_fp16": "Model2Vec classifier + KD, fp16", "model2vec_clf_int8": "Model2Vec classifier + KD, int8",
}
MARKERS = {"teacher": "s", "teacher_onnx_int8": "D", "distilmbert_kd": "^", "minilm_kd": "v", "statickd": "*",
           "statickd_compact": "P", "ft_kd_subword_q": "o", "ft_kd_subword": "X", "tfidf_svm_kd": "h", "model2vec_clf": "D",
           "sdstyle_small": "<", "sdstyle_large": ">", "frozen_ens": "*", "model2vec_clf_fp16": "d",
           "model2vec_clf_int8": "p"}
COLOR = {k: viz.color(k) for k in MARKERS}
COLOR["frozen_ens"] = viz.color("statickd")


def test_macro_f1(run: str) -> float:
    """Test macro-F1 of a run from its released predictions."""
    return ev.macro_f1(ev.eval_view("test").y.to_numpy(), ev.pred_view(run, "test"))


def load_points() -> tuple[dict, set]:
    pn = J(PAPER_NUMBERS)
    bs = J(ANALYSES_DIR / "benchmark_session_summary.json")
    ref = pn["eff.statickd.docs_per_sec_1c"]                       # 539.133, main benchmark
    pts = {}                                                         # key -> (throughput 1c, RAM, size, macro-F1)
    for k in ("teacher", "teacher_onnx_int8", "distilmbert_kd", "minilm_kd", "statickd", "statickd_compact",
              "ft_kd_subword_q", "ft_kd_subword", "tfidf_svm_kd", "model2vec_clf"):
        pts[k] = (pn[f"eff.{k}.docs_per_sec_1c"], pn[f"eff.{k}.ram"], pn[f"eff.{k}.size"], pn[f"{k}.test.macro"])
    later = set()
    sdstyle_ref = bs["sdstyle_session_statickd_1c"]["median"]      # 546.159
    for k in ("sdstyle_small", "sdstyle_large"):
        pts[k] = (pn[f"eff.{k}.docs_per_sec_1c"] / sdstyle_ref * ref, pn[f"eff.{k}.ram"], pn[f"eff.{k}.size"],
                  pn[f"{k}.test.macro"])
        later.add(k)
    frozen_session = bs["frozen_ensemble_session"]
    pts["frozen_ens"] = (frozen_session["frozen_ens"]["docs_per_sec"]["median"]
                         / frozen_session["statickd"]["docs_per_sec"]["median"] * ref,
                         frozen_session["frozen_ens"]["rss_model_mb"]["median"], frozen_session["frozen_ens"]["size_mb"]["median"],
                         test_macro_f1("frozen_ens012"))
    later.add("frozen_ens")
    precision_session = bs["reduced_precision_session"]
    for k in ("model2vec_clf_fp16", "model2vec_clf_int8"):
        pts[k] = (precision_session[k] / precision_session["statickd"] * ref if isinstance(precision_session[k], (int, float)) else
                  precision_session[k]["docs_per_sec"]["median"] / precision_session["statickd"]["docs_per_sec"]["median"] * ref,
                  None, precision_session[k]["size_mb"]["median"], test_macro_f1(k))
        later.add(k)
    return pts, later


def precision_session_ram(bs: dict, key: str) -> float:
    session = bs["reduced_precision_session"][key]
    return session["rss_model_mb"]["median"] if isinstance(session, dict) else None


def frontier(pts: dict, third: int) -> list:
    """Non-dominated keys for macro-F1 up, throughput up, and pts[k][third] down."""
    out = []
    for k, p in pts.items():
        if not any(q[0] >= p[0] and q[third] <= p[third] and q[3] >= p[3] and (q[0], q[third], q[3]) != (p[0], p[third], p[3])
                   for kk, q in pts.items() if kk != k):
            out.append(k)
    return out


def fig_tradeoff_memory() -> None:
    pts, later = load_points()
    bs = J(ANALYSES_DIR / "benchmark_session_summary.json")
    for k in ("model2vec_clf_fp16", "model2vec_clf_int8"):
        if pts[k][1] is None:
            pts[k] = (pts[k][0], precision_session_ram(bs, k), pts[k][2], pts[k][3])
    for k, p in pts.items():
        print(f"{k:22s} tput {p[0]:9.3f}  RAM {p[1]:7.1f}  size {p[2]:8.2f}  F1 {p[3]:.4f}{'  (separate session)' if k in later else ''}")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.85), sharey=True)
    for key, (tput, ram, _, f1) in pts.items():
        big = key == "statickd"
        for ax, x in ((axes[0], tput), (axes[1], ram)):
            if key in later:      # open marker: measured in a separate session, throughput scaled to the main benchmark
                ax.scatter(x, f1, s=110 if key == "frozen_ens" else 55, marker=MARKERS[key], facecolor="white",
                           edgecolor=COLOR[key], linewidth=1.2, zorder=4)
            elif key == "model2vec_clf":   # drawn above StaticKD, which it almost covers in panel (a)
                ax.scatter(x, f1, s=55, marker=MARKERS[key], color=COLOR[key], edgecolor="white", linewidth=0.6, zorder=5)
            else:
                ax.scatter(x, f1, s=150 if big else 55, marker=MARKERS[key], color=COLOR[key], zorder=3,
                           edgecolor="white", linewidth=0.6)
    # three objectives (higher macro-F1, higher throughput, lower RAM): ring the non-dominated models in both panels
    front3 = frontier(pts, 1)
    print("three-objective frontier (RAM):", sorted(front3))
    print("three-objective frontier (file size):", sorted(frontier(pts, 2)))
    for k in front3:
        for ax, x in ((axes[0], pts[k][0]), (axes[1], pts[k][1])):
            ax.scatter(x, pts[k][3], s=330 if k == "statickd" else 150, marker="o", facecolor="none", edgecolor="black",
                       linewidth=0.8, zorder=6)
    # two-objective Pareto frontiers from the point estimates: higher throughput is better in (a), lower RAM in (b)
    flat = [(p[0], p[1], p[3]) for p in pts.values()]
    for ax, col, better_high, where in ((axes[0], 0, True, "pre"), (axes[1], 1, False, "post")):
        front = [p for p in flat if not any(
            (q[col] >= p[col] if better_high else q[col] <= p[col]) and q[2] >= p[2]
            and (q[col] != p[col] or q[2] != p[2]) for q in flat)]
        front.sort(key=lambda p: p[col])
        ax.step([p[col] for p in front], [p[2] for p in front], where=where, color="0.55", ls="--", lw=0.9, zorder=2)
    axes[0].set_xlabel("throughput, 1 CPU core (articles/s, log)")
    axes[1].set_xlabel("model RAM (MiB, log)")
    axes[0].set_ylabel("macro-F1, test set")
    for ax, title in zip(axes, ("(a) accuracy vs. speed", "(b) accuracy vs. memory")):
        ax.set_xscale("log")
        ax.set_title(title)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[1].set_xticks([300, 1000, 3000])
    handles = []
    for k in pts:
        if k in later:
            handles.append(Line2D([], [], ls="", marker=MARKERS[k], ms=8 if k == "frozen_ens" else 6, color=COLOR[k],
                                  markerfacecolor="white", markeredgecolor=COLOR[k], markeredgewidth=1.2, label=NAMES[k]))
        else:
            handles.append(Line2D([], [], ls="", marker=MARKERS[k], ms=9 if k == "statickd" else 6, color=COLOR[k],
                                  label=NAMES[k]))
    handles.append(Line2D([], [], color="0.55", ls="--", lw=0.9, label="Pareto frontier"))
    handles.append(Line2D([], [], ls="", marker="o", ms=9, markerfacecolor="none", markeredgecolor="black", markeredgewidth=0.8,
                          label="three-objective frontier"))
    handles.append(Line2D([], [], ls="", marker="o", ms=6, markerfacecolor="white", markeredgecolor="0.35",
                          markeredgewidth=1.2, label="open: later session, scaled"))
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, -0.03))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_tradeoff_memory.pdf")
    fig.savefig(OUT / "fig_tradeoff_memory.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    viz.apply_style()
    fig_tradeoff_memory()
    print("written to", OUT)
