"""Draw the data figures of the paper and the supplement, and forest plots of the differences in Tables 7 and 8.

The forest plots, the vocabulary-size curve, and the accuracy-cost figure read the JSON files of the analysis scripts, so
run these scripts first: model_comparison, stage1_training, vocabulary_sizes, and cpu_benchmark_summary. The other
figures need only the data record. The two diagrams of the method are the TikZ files next to this script
(pdflatex fig_pipeline.tex, pdflatex fig_folding.tex).

Usage (from the project root): python scripts/figures/draw_figures.py [--only fig_vocab_curve ...]
Output: results/final/figures/<name>.pdf
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as ticker  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from statickd import analysis as an, comparisons as cmp, evaluation as ev, viz  # noqa: E402
from statickd.config import LABELS  # noqa: E402
from statickd.data import load_distillation_pool  # noqa: E402

FREQUENCY = "frequency_pruning_absorption"


# ----------------------------------------------------------------------------- forest plots
def fig_sig_forest() -> plt.Figure:
    """Paired test differences between StaticKD and the compared models that learn from the teacher (and the teacher)."""
    tests = cmp.load_result("model_comparison")["tests"]["primary"]
    runs = [m for m in cmp.BASELINES if "gpt4o" not in m]
    rows = [(cmp.NAMES[m], tests[m]["delta"], tests[m]["ci95"], tests[m]["ci90"], tests[m]["p_holm"] < 0.05) for m in runs]
    fig, ax = plt.subplots(figsize=(3.9, 4.3))
    viz.forest(ax, rows, cmp.MARGIN, r"$\Delta$ test macro-F1 (StaticKD $-$ model)", "compared model better", "StaticKD better",
               (2, 6, 8, 12))
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.05))
    return fig


def fig_ablation_forest() -> plt.Figure:
    """Test differences of the ten variants that change one training component of Stage 1."""
    names = {"random_init": "Randomly initialized embeddings", "frozen": "Frozen embeddings", "emm_only": "EMMediaTopic only",
             "data130k": "130,000 distillation articles", "hard": "Hard teacher labels", "tau0.5": r"$\tau=0.5$", "tau2": r"$\tau=2$",
             "tau4": r"$\tau=4$", "no_tdrop": "No token dropout", "mlp": "Hidden layer with 512 units"}
    tests = cmp.load_result("stage1_training")["tests"]["test"]
    rows = [(label, tests[c]["delta"], tests[c]["ci95"], tests[c]["ci90"], tests[c]["p_holm"] < 0.05) for c, label in names.items()]
    fig, ax = plt.subplots(figsize=(4.9, 3.5))
    viz.forest(ax, rows, cmp.MARGIN, r"$\Delta$ test macro-F1 (variant $-$ Stage 1 as proposed)", "variant worse", "variant better",
               (2, 4, 8))
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.05))
    return fig


# ----------------------------------------------------------------------------- vocabulary size
def fig_vocab_curve() -> plt.Figure:
    """Test macro-F1, accuracy on four Indian languages, and memory against the number of kept pieces."""
    curves = {"stage2": ("Stage 2", viz.BLUE, "o", "-"), FREQUENCY: ("frequency pruning\n+ absorption", viz.ORANGE, "s", "--"),
              "frequency_pruning": ("frequency pruning", viz.GREEN, "^", ":")}
    star_label = {"f1": (343, 0.5335), "indian": (343, 0.548), "memory": (322, 366)}
    label_at = {"f1": {"stage2": (205, 0.517), FREQUENCY: (142, 0.4975), "frequency_pruning": (258, 0.4525)},
                "indian": {"stage2": (180, 0.505), FREQUENCY: (145, 0.185), "frequency_pruning": (145, -0.052)},
                "memory": {"stage2": (165, 330), FREQUENCY: (310, 172)}}
    res = cmp.load_result("vocabulary_sizes")
    tests = res["test"]["tests"]["stage2 - stage1"]
    sizes = [int(s) for s in tests]
    run = lambda method, s: "statickd" if (method, s) == ("stage2", 335_441) else f"{method}_{s}"  # noqa: E731
    value = {"f1": res["test"]["score"].__getitem__, "indian": lambda r: res["points"][r]["indian_accuracy"],
             "memory": lambda r: res["points"][r]["memory_mib"]}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8))
    panels = (("f1", "test macro-F1", "(a) All 47 languages"), ("indian", "test accuracy", "(b) Four Indian languages"),
              ("memory", "memory (MiB)", "(c) Memory"))
    for ax, (key, ylabel, title) in zip(axes, panels):
        ref = value[key](cmp.STAGE1)
        if key == "f1":
            ax.axhspan(ref - cmp.MARGIN, ref + cmp.MARGIN, color=viz.LIGHT, lw=0, zorder=0)
            ax.text(147, ref + 0.0085, "within ±0.01 of Stage 1", fontsize=6.8, color=viz.GREY, va="top")
        ax.axhline(ref, color=viz.GREY, lw=0.8, zorder=1)
        ax.scatter([500.353], [ref], marker="D", s=34, color=viz.INK, zorder=4)
        below = key == "memory"
        ax.annotate("Stage 1", (500.353, ref), xytext=(0, -7 if below else 5), textcoords="offset points", ha="center",
                    va="top" if below else "bottom", fontsize=7)
        for method, (label, color, marker, line) in curves.items():
            xs, ys = [s / 1000 for s in sizes], [value[key](run(method, s)) for s in sizes]
            ax.plot(xs, ys, color=color, ls=line, lw=1.5, zorder=2)
            for s, x, v in zip(sizes, xs, ys):
                hollow = method == "stage2" and key == "f1" and tests[str(s)]["tost_p_holm"] >= 0.05
                star = method == "stage2" and s == 335_441
                ax.scatter(x, v, marker="*" if star else marker, s=150 if star else 24, zorder=5 if star else 3,
                           facecolor="white" if hollow else color, edgecolor="white" if star else color, linewidth=0.8 if star else 1.1)
            if method in label_at[key]:
                both = below and method != "stage2"
                words = "both versions of\nfrequency pruning" if both else label
                if key == "f1" and method == FREQUENCY:
                    words = label.replace(" pruning", "\npruning")
                ax.text(*label_at[key][method], words, color=viz.INK if both else color, fontsize=7.2, fontweight="bold", va="center",
                        linespacing=1.05)
        ax.text(*star_label[key], "StaticKD", color=viz.BLUE, fontsize=8.5, fontweight="bold", va="center", ha="right" if below else "left")
        ax.set(xlabel="kept pieces (thousands)", ylabel=ylabel, title=title, xticks=[150, 250, 350, 450], xlim=(135, 540))
        if key == "indian":
            ax.set_ylim(-0.095, 0.68)
    handles = [Line2D([], [], ls="", marker="*", ms=11, markerfacecolor=viz.BLUE, markeredgecolor="white", label="StaticKD (335,441 pieces)"),
               Line2D([], [], ls="", marker="o", ms=5, color=viz.BLUE, label="equivalent to Stage 1 (panel a)"),
               Line2D([], [], ls="", marker="o", ms=5, markerfacecolor="white", markeredgecolor=viz.BLUE,
                      label="equivalence not shown (panel a)")]
    legend = fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.02))
    legend.get_texts()[0].set(fontweight="bold", color=viz.BLUE)
    fig.tight_layout(w_pad=1.4)
    return fig


# ----------------------------------------------------------------------------- languages
def language_changes() -> pd.DataFrame:
    """Accuracy per language of the teacher, Stage 1, StaticKD, and frequency pruning with absorption."""
    test = ev.eval_set("test")
    articles = load_distillation_pool()["lang"].value_counts()
    runs = {"teacher": cmp.TEACHER, "stage1": cmp.STAGE1, "statickd": cmp.STATICKD, "frequency": f"{FREQUENCY}_335441"}
    correct = pd.DataFrame({k: ev.load_pred(r, "test") == test["y"].to_numpy() for k, r in runs.items()})
    table = correct.groupby(test["lang"].to_numpy()).mean()
    table.insert(0, "distillation_articles", articles.reindex(table.index).fillna(0).astype(int))
    table["change_statickd"], table["change_frequency"] = table["statickd"] - table["stage1"], table["frequency"] - table["stage1"]
    return table


def fig_per_language() -> plt.Figure:
    """Effect of the vocabulary reduction and accuracy of StaticKD per language.

    One row per language with fewer than 500 distillation articles, and one row with all other languages."""
    t = language_changes()
    few = t[t["distillation_articles"].between(1, 499)].sort_values("change_frequency", ascending=False)
    none = t[t["distillation_articles"] == 0].sort_values("change_frequency", ascending=False)
    rest = t[t["distillation_articles"] >= 500]
    row = {lang: k for k, lang in enumerate(none.index[::-1])}
    base = len(none) + 0.8
    row.update({lang: base + k for k, lang in enumerate(few.index[::-1])})
    top = base + len(few) + 0.8
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.5), sharey=True)
    panels = ((axes[0], "change_frequency", viz.ORANGE, "s", "change_statickd"), (axes[1], "teacher", viz.INK, "D", "statickd"))
    for ax, other, color, marker, own in panels:
        for lang, y in row.items():
            r = t.loc[lang]
            ax.plot([r[other], r[own]], [y, y], color="#C3CDD2", lw=1.6, zorder=1, solid_capstyle="round")
            ax.scatter(r[other], y, s=26, marker=marker, color=color, edgecolor="white", linewidth=0.6, zorder=3)
            ax.scatter(r[own], y, s=46, marker="o", color=viz.BLUE, edgecolor="white", linewidth=0.6, zorder=4)
        ax.scatter(rest[other], [top + 0.22] * len(rest), s=16, marker=marker, color=color, alpha=0.55, lw=0, zorder=3)
        ax.scatter(rest[own], [top - 0.22] * len(rest), s=16, marker="o", color=viz.BLUE, alpha=0.55, lw=0, zorder=4)
        for low, high in ((-0.6, len(none) - 0.4), (base - 0.6, base + len(few) - 0.4), (top - 0.6, top + 0.6)):
            ax.axhspan(low, high, color=viz.LIGHT, alpha=0.6, lw=0, zorder=0)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].axvline(0, color=viz.GREY, lw=0.8, zorder=1)
    axes[0].set_yticks([*row.values(), top], [*(an.LANGUAGE_NAMES[x] for x in row), f"{len(rest)} other languages"])
    axes[0].set_ylim(-0.7, top + 0.7)
    axes[0].set(xlabel="accuracy change from Stage 1", title="(a) Effect of the vocabulary reduction")
    axes[1].set(xlabel="test accuracy", title="(b) StaticKD and the teacher", xlim=(0, 1))
    groups = ((len(none) / 2 - 0.5, "no distillation\narticles"), (base + len(few) / 2 - 0.5, "1 to 499\narticles"), (top, "at least 500"))
    for y, words in groups:
        axes[1].annotate(words, (1.02, y), xycoords=("axes fraction", "data"), va="center", fontsize=7.5, fontweight="bold", annotation_clip=False)
    dot = lambda m, c, s: Line2D([], [], ls="", marker=m, ms=5.5, color=c, label=s)  # noqa: E731
    axes[0].legend(handles=[dot("o", viz.BLUE, "StaticKD (Stage 2)"), dot("s", viz.ORANGE, "frequency pruning + absorption")],
                   loc="upper center", ncol=2, bbox_to_anchor=(0.42, -0.1), columnspacing=1.0, handletextpad=0.2)
    axes[1].legend(handles=[dot("o", viz.BLUE, "StaticKD"), dot("D", viz.INK, "teacher")], loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.1))
    for ax in axes:
        ax.get_legend().get_texts()[0].set(fontweight="bold", color=viz.BLUE)
    fig.tight_layout(w_pad=1.0)
    return fig


# ----------------------------------------------------------------------------- accuracy and cost
# run: (label, color, label place in panel a, label place in panel b); a place is (dx, dy, alignment[, other label])
TRADEOFF = {
    "teacher_xlmr_large": ("Teacher, 32-bit", viz.INK, (0, 7, "center"), (0, -14, "center")),
    "teacher_xlmr_large_onnx_int8": ("Teacher, 8-bit", viz.INK, (8, 0, "left"), (-8, 0, "right")),
    "minilm_l6_kd_512_tokens": ("MiniLM-L6, 512 tokens", viz.PLUM, (8, 1, "left"), (13, 1, "left")),
    "minilm_l6_kd": ("MiniLM-L6", viz.PLUM, (8, 1, "left"), (8, 1, "left")),
    "distilmbert_kd_512_tokens": ("DistilmBERT, 512 tokens", viz.PLUM, (0, 7, "center"), (14, 0, "left")),
    "distilmbert_kd": ("DistilmBERT", viz.PLUM, (8, -1, "left"), (8, -1, "left")),
    "model2vec_classifier_kd": ("Model2Vec", viz.GREEN, (-6, 7, "right"), None),
    "model2vec_classifier_kd_fp16": ("Model2Vec,\n8, 16, 32 bits", viz.GREEN, None, (-5, 7, "center")),
    "model2vec_classifier_kd_int8": ("", viz.GREEN, None, None),
    "tfidf_svm_kd": ("TF-IDF + SVM", viz.SAND, (-8, 0, "right"), (0, 7, "center")),
    "fasttext_kd_subword": ("fastText", viz.SAND, (-8, 2, "right"), (0, 7, "center")),
    "fasttext_kd_subword_quantized": ("fastText, quantized", viz.SAND, (-8, -1, "right"), (0, -13, "center")),
    "sdstyle_kd_0_13b_seed0": ("SD-style", viz.SAND, (-8, -5, "right"), (9, -14, "center", "SD-style, two sizes")),
    "sdstyle_kd_0_27b_seed0": ("", viz.SAND, None, None),
    "stage2_250000": ("250,000 pieces", viz.BLUE, (-9, -5, "right"), (5, -23, "center", "250,000\npieces")),
    "statickd": ("StaticKD", viz.BLUE, (-11, -4, "right"), (-7, 10, "center")),
}


def tradeoff_points() -> tuple[dict, dict]:
    """Speed, memory, and test macro-F1 per model, and the Pareto-optimal models.

    The speed of a model that was not measured in the main sessions is the speed of StaticKD divided by its speed ratio."""
    models = cmp.load_result("cpu_benchmark_summary")["models"]
    speed = models[cmp.STATICKD]["docs_per_sec"]
    points = {m: {"speed": speed / models[m]["speed_of_statickd_relative_to_model"], "memory": models[m]["rss_model_mb"],
                  "macro_f1": cmp.score(m)} for m in TRADEOFF}

    def frontier(objectives):
        """Models that no other model matches or exceeds in every listed objective."""
        v = {m: [p[o] * (-1 if o == "memory" else 1) for o in objectives] for m, p in points.items()}
        return [m for m in v if not any(all(a >= b for a, b in zip(v[k], v[m])) and v[k] != v[m] for k in v if k != m)]

    return points, {"speed": frontier(("speed", "macro_f1")), "memory": frontier(("memory", "macro_f1")),
                    "all": frontier(("speed", "memory", "macro_f1"))}


def fig_tradeoff_memory() -> plt.Figure:
    """Test macro-F1 against the speed on one core and against the memory, with Pareto frontiers."""
    points, optimal = tradeoff_points()
    sizes = cmp.load_result("vocabulary_sizes")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.0), sharey=True)
    for method, color, line, marker in ((FREQUENCY, viz.ORANGE, "--", "s"), ("stage2", viz.BLUE, "-", "o")):
        runs = ["statickd" if (method, s) == ("stage2", "335441") else f"{method}_{s}" for s in sizes["test"]["tests"]["stage2 - stage1"]]
        axes[1].plot([sizes["points"][r]["memory_mib"] for r in runs], [sizes["test"]["score"][r] for r in runs], color=color, ls=line,
                     lw=1.4, marker=marker, ms=3.4, zorder=3)
    axes[1].text(103, 0.531, "Stage 2,\nseven sizes", color=viz.BLUE, fontsize=7, fontweight="bold", va="bottom")
    axes[1].text(232, 0.4725, "frequency pruning\n+ absorption", color=viz.ORANGE, fontsize=7, fontweight="bold", va="center")
    for column, (ax, cost) in enumerate(zip(axes, ("speed", "memory"))):
        for m, p in points.items():
            label, color, *places = TRADEOFF[m]
            own = m == cmp.STATICKD
            ax.scatter(p[cost], p["macro_f1"], marker="*" if own else "o", s=210 if own else 38, zorder=7 if own else 5,
                       facecolor=color if m in optimal["all"] else "white", edgecolor="white" if own else color, linewidth=0.8 if own else 1.3)
            if place := places[column]:
                ax.annotate(place[3] if len(place) > 3 else label, (p[cost], p["macro_f1"]), xytext=place[:2], textcoords="offset points",
                            ha=place[2], va="center" if place[2] != "center" else "bottom", linespacing=1.05, fontsize=8.5 if own else 6.8,
                            fontweight="bold" if own else "normal", color=color, zorder=8)
        line = sorted((points[m][cost], points[m]["macro_f1"]) for m in optimal[cost])
        ax.step(*zip(*line), where="pre" if cost == "speed" else "post", color="#9AA8AF", ls=":", lw=1.3, zorder=2)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.tick_params(axis="x", which="minor", length=0)
    axes[0].set(xlim=(0.1, 1000), ylim=(0.415, 0.614), xlabel="articles per second on one CPU core (right is faster)", ylabel="test macro-F1",
                title="(a) Accuracy and speed")
    axes[1].set(xlim=(98, 6500), xlabel="memory in MiB (left is smaller)", title="(b) Accuracy and memory")
    axes[1].set_xticks([100, 300, 1000, 3000])
    handles = [Line2D([], [], ls="", marker="o", ms=6, color=viz.INK, label="Pareto-optimal in accuracy, speed, and memory"),
               Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=viz.INK, mew=1.3, label="not Pareto-optimal"),
               Line2D([], [], color="#9AA8AF", ls=":", lw=1.3, label="Pareto frontier of the panel")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.02))
    fig.tight_layout(w_pad=1.2)
    return fig


# ----------------------------------------------------------------------------- test set
def fig_testset_composition() -> plt.Figure:
    """Test articles per language and origin of their labels, grouped by the amount of distillation data."""
    test = ev.eval_set("test")
    tier = an.language_info(test, load_distillation_pool()["lang"].value_counts())["distil_tier"]
    counts = test.groupby(["lang", "label_origin"]).size().unstack(fill_value=0)
    order, bounds = [], []
    for name in an.GROUP_ORDER["distil_tier"]:
        langs = sorted(tier.index[tier == name], key=lambda x: -counts.loc[x].sum())
        bounds.append(("no articles" if name == "none" else f"{name} articles", len(order), len(order) + len(langs)))
        order += langs
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    x = [i + 1.0 * sum(i >= end for *_, end in bounds) for i in range(len(order))]     # a gap between the groups
    bottom = [0] * len(order)
    for origin in ("human_annotation", "publisher_category", "publisher_section_jsonld"):
        heights = counts.loc[order, origin].tolist()
        ax.bar(x, heights, bottom=bottom, color=viz.ORIGIN_COLORS[origin], width=0.82, label=an.ORIGIN_NAMES[origin], edgecolor="white",
               linewidth=0.5, zorder=3)
        bottom = [b + v for b, v in zip(bottom, heights)]
    top = max(bottom)
    for name, a, b in bounds:
        ax.axvspan(x[a] - 0.75, x[b - 1] + 0.75, color=viz.LIGHT, alpha=0.6, lw=0, zorder=0)
        ax.text((x[a] + x[b - 1]) / 2, top * 1.17, name, ha="center", va="center", fontsize=8, fontweight="bold")
        ax.text((x[a] + x[b - 1]) / 2, top * 1.08, f"{b - a} languages", ha="center", va="center", fontsize=7.5)
    ax.set_xticks(x, [an.LANGUAGE_NAMES[lang] for lang in order], rotation=90, fontsize=6.8)
    ax.tick_params(axis="x", length=0)
    ax.set(xlim=(x[0] - 0.8, x[-1] + 0.8), ylim=(0, top * 1.24), ylabel="test articles")
    ax.set_yticks(range(0, 801, 200))     # no grid line behind the group names
    ax.set_title("Amount of distillation data per language", loc="center", pad=4)
    ax.grid(axis="x", visible=False)
    ax.legend(title="origin of the test labels", title_fontsize=7.5, loc="upper right", bbox_to_anchor=(0.53, 0.84))
    return fig


def fig_testset_heatmap() -> plt.Figure:
    """Test articles for each language and topic, with the most frequent label origin of the language."""
    short = {"human_annotation": "human", "publisher_category": "category", "publisher_section_jsonld": "section"}
    test = ev.eval_set("test")
    ct = pd.crosstab(test["lang"], test["label"]).reindex(columns=LABELS, fill_value=0)
    ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index]
    origin = test.groupby("lang")["label_origin"].agg(lambda s: s.mode()[0])
    fig, ax = plt.subplots(figsize=(6.6, 8.4))
    image = ax.imshow(ct.values, cmap="Blues", aspect="auto", vmin=0, vmax=50)
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=60, ha="right")
    ax.set_yticks(range(len(ct)), [f"{an.LANGUAGE_NAMES[lang]} ({short[origin[lang]]})" for lang in ct.index], fontsize=6.5)
    ax.grid(False)
    ax.set_xticks([i - 0.5 for i in range(1, len(LABELS))], minor=True)
    ax.set_yticks([i - 0.5 for i in range(1, len(ct))], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.35, label="test articles", ticks=[0, 10, 20, 30, 40, 50], pad=0.02)
    bar.ax.set_yticklabels(["0", "10", "20", "30", "40", "50 or more"])
    bar.outline.set_visible(False)
    return fig


FIGURES = {f.__name__: f for f in (fig_testset_composition, fig_vocab_curve, fig_per_language, fig_sig_forest, fig_tradeoff_memory,
                                   fig_testset_heatmap, fig_ablation_forest)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=list(FIGURES), default=list(FIGURES))
    args = parser.parse_args()
    plt.switch_backend("Agg")
    viz.apply_style()
    for name in args.only:
        fig = FIGURES[name]()
        print("wrote", viz.save(fig, name).name)
        plt.close(fig)
    if "fig_tradeoff_memory" in args.only:
        print("Pareto-optimal in accuracy, speed, and memory:", ", ".join(tradeoff_points()[1]["all"]))


if __name__ == "__main__":
    main()
