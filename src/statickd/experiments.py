"""The registry of every Stage 1 training run reported in the paper.

Each run changes ONE factor of Stage 1 as proposed (one seed):
    potion-multilingual init, fine-tuned embeddings, linear head, soft teacher labels with tau = 1,
    token dropout 0.2, 285,999 distillation documents in 69 languages, 6 epochs.
The Stage 1 table of StaticKD is the average of the tables of the seeds 0, 1, and 2. Stage 2 (statickd.vocab_folding)
needs no training. All runs are trained with the same code (statickd.student.train).
"""
from statickd.student import StaticKDConfig

MAIN_SEEDS = tuple(range(10))       # Stage 1 as proposed: 10 seeds (also gives the 120 three-seed ensembles)
ABLATION_SEEDS = tuple(range(5))    # every ablation / temperature setting: 5 seeds
OPTIONAL_SEEDS = tuple(range(3))    # optional components: 3 seeds
ENSEMBLE_SEEDS = (0, 1, 2)          # seeds averaged into the Stage 1 table of StaticKD

# code -> (description, config overrides, seeds)
ABLATIONS = {
    "full":         ("Stage 1 as proposed (one seed)", {}, MAIN_SEEDS),
    "hard":         ("Hard teacher labels (arg-max, cross-entropy) instead of soft labels",
                     {"loss": "hard"}, ABLATION_SEEDS),
    "emm_only":     ("Distillation data EMMediaTopic only (4 languages, 20k documents)",
                     {"sources": ("emmediatopic",), "epochs": 10}, ABLATION_SEEDS),
    "data130k":     ("130k distillation documents (no extra CC-News)",
                     {"sources": ("emmediatopic", "ccnews")}, ABLATION_SEEDS),
    "random_init":  ("Randomly initialized embeddings (no potion-multilingual)",
                     {"init": "random"}, ABLATION_SEEDS),
    "frozen":       ("Frozen potion embeddings, only the linear head is trained",
                     {"freeze_embeddings": True}, ABLATION_SEEDS),
    "no_tdrop":     ("No token dropout", {"token_dropout": 0.0}, ABLATION_SEEDS),
    "mlp":          ("512-unit MLP head (cannot be folded)", {"hidden": 512}, ABLATION_SEEDS),
    "tau0.5":       ("Temperature tau = 0.5", {"temperature": 0.5}, ABLATION_SEEDS),
    "tau2":         ("Temperature tau = 2", {"temperature": 2.0}, ABLATION_SEEDS),
    "tau4":         ("Temperature tau = 4", {"temperature": 4.0}, ABLATION_SEEDS),
    "bigram":       ("+ hashed bigram table 2^21", {"bigram_bits": 21}, OPTIONAL_SEEDS),
    "idf":          ("+ idf^0.5-weighted pooling", {"idf_power": 0.5}, OPTIONAL_SEEDS),
    "conf":         ("+ document weight = teacher confidence", {"conf_weight": 1.0}, OPTIONAL_SEEDS),
    "gpt_ce":       ("+ cross-entropy on GPT-4o labels (weight 1)", {"gpt_weight": 1.0}, OPTIONAL_SEEDS),
}


def run_name(code: str, seed: int) -> str:
    return f"{code}_s{seed}"


def config_for(code: str, seed: int) -> StaticKDConfig:
    _, overrides, _ = ABLATIONS[code]
    return StaticKDConfig(name=run_name(code, seed), seed=seed, **overrides)


def all_runs() -> list[tuple[str, int]]:
    return [(code, seed) for code, (_, _, seeds) in ABLATIONS.items() for seed in seeds]
