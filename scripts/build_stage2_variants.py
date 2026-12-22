"""Build every reduced token-logit table of the paper except StaticKD itself, and store its predictions.

Groups:
    variants        selection scores, one ranking over all scripts, and no absorption (Table 4)
    sizes           Stage 2 and frequency pruning at seven vocabulary sizes (Fig. 3, Table S5)
    frozen          Stage 2 on the Stage 1 table with frozen embeddings (Table 4)
    other_tables    all methods on ten other token-logit tables (Table 6)
    seed_ensembles  Stage 2 on the 120 ensembles of three of the ten Stage 1 seeds (Section 6.7)

The groups variants and sizes need only the data record: the Stage 1 table and, for frequency pruning, the distillation
texts. The other groups need trained students (scripts/train_statickd.py, and scripts/extra_training/ for the linear
Model2Vec classifier). Nothing is trained here, and a CPU is enough.

Usage (from the project root):
    python scripts/build_stage2_variants.py                              # variants and sizes
    python scripts/build_stage2_variants.py --groups frozen other_tables seed_ensembles
    python scripts/build_stage2_variants.py --only stage2_250000 --check # compare the test topics with the data record
Output: models/variants/<run>/, results/final/predictions/<run>__<set>.npz, and for the seed ensembles
results/final/predictions/seed_ensembles/{stage1,stage2}.parquet
"""
import argparse
import itertools
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from statickd import evaluation as ev  # noqa: E402
from statickd.experiments import ENSEMBLE_SEEDS, MAIN_SEEDS, run_name  # noqa: E402
from statickd.paths import (ADDITIONAL_MODELS_DIR, LOCAL_SEED_ENSEMBLES_DIR, SEED_ENSEMBLES_DIR, STAGE1_MODEL,  # noqa: E402
                            STUDENTS_DIR, VARIANTS_DIR)
from statickd.student import StaticKDModel, encode, ensemble, token_counts  # noqa: E402
from statickd.vocab_folding import N_PIECES, Stage1Table  # noqa: E402

SIZES = (450_000, 400_000, N_PIECES, 300_000, 250_000, 200_000, 150_000)
FREQUENCY = {"frequency_pruning": False, "frequency_pruning_absorption": True}     # method -> absorption
# run -> options of Stage 2
VARIANTS = {
    "stage2_no_absorption": {"absorption": False},
    "stage2_score_probability_and_row_deviation": {"score": "probability_and_row_deviation", "absorption": False},
    "stage2_score_probability": {"score": "probability", "absorption": False},
    "stage2_score_row_deviation": {"score": "row_deviation", "absorption": False},
    "stage2_one_ranking": {"per_script": False},
    "stage2_one_ranking_no_absorption": {"per_script": False, "absorption": False},
    "stage2_one_ranking_score_probability": {"score": "probability", "per_script": False, "absorption": False},
}
# table of Table 6 -> training variant of Stage 1 (statickd.experiments)
OTHER_TABLES = {"hard_labels": "hard", "emmediatopic_only": "emm_only", "130k_documents": "data130k",
                "random_init_embeddings": "random_init", "frozen_embeddings": "frozen", "no_token_dropout": "no_tdrop",
                "tau_0_5": "tau0.5", "tau_2": "tau2", "tau_4": "tau4", "model2vec_linear": None}
LINEAR_MODEL2VEC = ADDITIONAL_MODELS_DIR / "m2v_lin_nonorm_ens012_folded"


class Builder:
    """Lazy inputs: backoff segmentations (one tokenizer for all tables) and token counts are computed at most once."""

    def __init__(self, sets: tuple[str, ...], check: bool):
        self.sets, self.check, self.start = sets, check, time.perf_counter()
        self._tables, self._counts, self.different = {}, None, []

    def table(self, path: Path) -> Stage1Table:
        if path not in self._tables:
            first = next(iter(self._tables.values()), None)
            if first is None:
                self._tables[path] = Stage1Table(path)
            else:
                if (path / "tokenizer.json").read_bytes() != (first.path / "tokenizer.json").read_bytes():
                    raise SystemExit(f"{path} uses another tokenizer")
                self._tables[path] = Stage1Table(path, first.vocab, first.segmentations)
        return self._tables[path]

    def counts(self) -> np.ndarray:
        if self._counts is None:
            self._counts = token_counts(STAGE1_MODEL)
        return self._counts

    def score(self, run: str, path: Path) -> None:
        ev.evaluate_model(run, StaticKDModel(path), self.sets, overwrite=True, batch_size=256)
        note = ""
        if self.check and "test" in self.sets:
            released = pd.read_parquet(ev.released_prediction_path(run, "test")).set_index("doc_id")["predicted_label_id"]
            same = ev.load_pred(run, "test") == released.loc[ev.eval_set("test")["doc_id"]].to_numpy()
            note = f"  same topic as the data record: {same.sum():,} of {len(same):,}"
            if not same.all():
                self.different.append(run)
        print(f"{run} ({time.perf_counter() - self.start:.0f} s){note}", flush=True)


def jobs(groups) -> dict[str, tuple]:
    """run -> (Stage 1 table, method, options). Method None scores the table with all pieces."""
    out = {}
    if "variants" in groups:
        out.update({run: (STAGE1_MODEL, "stage2", options) for run, options in VARIANTS.items()})
    if "sizes" in groups:
        out.update({f"stage2_{n}": (STAGE1_MODEL, "stage2", {"n_pieces": n}) for n in SIZES if n != N_PIECES})
        out.update({f"{m}_{n}": (STAGE1_MODEL, m, {"n_pieces": n}) for m in FREQUENCY for n in SIZES})
    if "frozen" in groups:
        frozen = VARIANTS_DIR / "stage1_frozen_embeddings"
        out.update({"stage1_frozen_embeddings": (frozen, None, {}), "statickd_frozen_embeddings": (frozen, "stage2", {}),
                    "statickd_frozen_embeddings_no_absorption": (frozen, "stage2", {"absorption": False})})
    if "other_tables" in groups:
        for t in OTHER_TABLES:
            source = VARIANTS_DIR / f"other_table_{t}_all_pieces"
            out[source.name] = (source, None, {})
            out.update({f"other_table_{t}_{m}": (source, m, {}) for m in ("stage2", *FREQUENCY)})
    return out


def prepare(source: Path) -> None:
    """Average the three trained students of an unreduced table."""
    if (source / "model.npz").exists():
        return
    table = "frozen_embeddings" if source.name == "stage1_frozen_embeddings" else source.name[len("other_table_"):-len("_all_pieces")]
    code = OTHER_TABLES[table]
    if code is None:
        shutil.copytree(LINEAR_MODEL2VEC, source)
    else:
        ensemble([STUDENTS_DIR / run_name(code, s) for s in ENSEMBLE_SEEDS], source)


def build(b: Builder, run: str, source: Path, method: str | None, options: dict) -> None:
    prepare(source)
    out = source if method is None else VARIANTS_DIR / run
    if method == "stage2":
        b.table(source).fold(out, name=run, **options)
    elif method:
        b.table(source).prune_by_frequency(out, b.counts(), absorption=FREQUENCY[method], name=run, **options)
    b.score(run, out)


def seed_ensembles(b: Builder, limit: int | None) -> None:
    """Test topics of every ensemble of three seeds before and after Stage 2. The tables are not kept."""
    test = ev.eval_set("test")
    topics = {"stage1": {}, "stage2": {}}
    combinations = list(itertools.combinations(MAIN_SEEDS, 3))[:limit]
    ids, scores = None, {}     # the students share one tokenizer; Stage 1 of an ensemble scores the mean of its seeds
    for s in sorted({s for seeds in combinations for s in seeds}):
        model = StaticKDModel(STUDENTS_DIR / run_name("full", s))
        ids = ids or encode(model.tokenizer, test["text"].tolist(), model.max_tokens)
        scores[s] = np.stack([model.table[i].mean(axis=0, dtype=np.float32) for i in ids]) + model.bias
    shared = b.table(STAGE1_MODEL)
    for seeds in combinations:
        name = "seeds_" + "_".join(map(str, seeds))
        with tempfile.TemporaryDirectory() as tmp:
            source = ensemble([STUDENTS_DIR / run_name("full", s) for s in seeds], Path(tmp) / "stage1")
            out = Stage1Table(source, shared.vocab, shared.segmentations).fold(Path(tmp) / "stage2")
            topics["stage2"][name] = ev.predict_logits(StaticKDModel(out), test["text"].tolist(), 256).argmax(1)
        topics["stage1"][name] = (sum(scores[s] for s in seeds) / 3).argmax(1)
        note = ""
        if b.check:
            for stage in topics:
                released = pd.read_parquet(SEED_ENSEMBLES_DIR / f"{stage}.parquet", columns=["doc_id", name]).set_index("doc_id")[name]
                same = (topics[stage][name] == released.loc[test["doc_id"]].to_numpy()).sum()
                note += f"  {stage}: {same:,} of {len(test):,} topics as in the data record"
                if same != len(test):
                    b.different.append(f"{stage}/{name}")
        print(f"{name} ({time.perf_counter() - b.start:.0f} s){note}", flush=True)
    LOCAL_SEED_ENSEMBLES_DIR.mkdir(parents=True, exist_ok=True)
    for stage, columns in topics.items():
        pd.DataFrame({"doc_id": test["doc_id"], **columns}).to_parquet(LOCAL_SEED_ENSEMBLES_DIR / f"{stage}.parquet", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", nargs="*", default=["variants", "sizes"],
                        choices=["variants", "sizes", "frozen", "other_tables", "seed_ensembles"])
    parser.add_argument("--only", nargs="*", help="build only these runs")
    parser.add_argument("--sets", nargs="*", default=list(ev.EVAL_SETS), choices=ev.EVAL_SETS)
    parser.add_argument("--check", action="store_true", help="compare the predicted test topics with the data record")
    parser.add_argument("--max-ensembles", type=int, help="build only the first seed ensembles")
    args = parser.parse_args()
    b = Builder(tuple(args.sets), args.check)
    for run, job in jobs(args.groups).items():
        if not args.only or run in args.only:
            build(b, run, *job)
    if "seed_ensembles" in args.groups:
        seed_ensembles(b, args.max_ensembles)
    if b.different:
        raise SystemExit("different from the data record: " + ", ".join(b.different))


if __name__ == "__main__":
    main()
