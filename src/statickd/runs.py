"""Names of the runs and evaluation sets in the released data record.

The training and evaluation code names its runs with short internal names (for example `full_s0` or
`minilm_kd_t1`); the released record uses descriptive public names (`statickd_seed0`, `minilm_l6_kd`) listed in
`predictions/runs.csv` of the record. This module is the only place that maps one to the other.
"""
from __future__ import annotations

import re

# StaticKD registry codes (statickd.experiments.ABLATIONS) and seed-based baselines -> public prefix + "_seed<k>"
SEEDED = {
    "full": "statickd",
    "hard": "ablation_hard_labels",
    "emm_only": "ablation_emmediatopic_only",
    "data130k": "ablation_130k_documents",
    "random_init": "ablation_random_init_embeddings",
    "frozen": "ablation_frozen_embeddings",
    "no_tdrop": "ablation_no_token_dropout",
    "mlp": "ablation_mlp_head",
    "tau0.5": "ablation_tau_0_5",
    "tau2": "ablation_tau_2",
    "tau4": "ablation_tau_4",
    "ccnews20k": "control_ccnews_only_20k",
    "bigram": "addition_bigram_hashing",
    "idf": "addition_idf_pooling",
    "conf": "addition_confidence_weighting",
    "gpt_ce": "addition_gpt4o_cross_entropy",
    "sdstyle_small": "sdstyle_kd_0_13b",
    "sdstyle_large": "sdstyle_kd_0_27b",
}

# every other run: internal name -> public name
FIXED = {
    "teacher": "teacher_xlmr_large",
    "teacher_onnx_int8": "teacher_xlmr_large_onnx_int8",
    "statickd": "statickd",
    "statickd_compact": "statickd_compact",
    "statickd_len512": "statickd_512_tokens",
    "frozen_ens012": "statickd_frozen_embeddings_ensemble",
    "ft_kd_word": "fasttext_kd_word",
    "ft_kd_subword": "fasttext_kd_subword",
    "ft_kd_subword_q": "fasttext_kd_subword_quantized",
    "tfidf_svm_kd": "tfidf_svm_kd",
    "model2vec_clf": "model2vec_classifier_kd",
    "model2vec_clf_fp16": "model2vec_classifier_kd_fp16",
    "model2vec_clf_int8": "model2vec_classifier_kd_int8",
    "m2v_lin": "model2vec_linear_head",
    "m2v_lin_nonorm_folded": "model2vec_linear_head_folded_seed0",
    "m2v_lin_nonorm_s1_folded": "model2vec_linear_head_folded_seed1",
    "m2v_lin_nonorm_s2_folded": "model2vec_linear_head_folded_seed2",
    "m2v_lin_nonorm_ens012_folded": "model2vec_linear_head_folded_ensemble",
    "minilm_kd_t1": "minilm_l6_kd",
    "minilm_kd_t2": "minilm_l6_kd_tau2",
    "minilm_kd_t1_len512": "minilm_l6_kd_512_tokens",
    "distilmbert_kd": "distilmbert_kd",
    "distilmbert_kd_len512": "distilmbert_kd_512_tokens",
    "minilm_kd_onnx_fp32": "minilm_l6_kd_onnx_fp32",
    "minilm_kd_onnx_int8": "minilm_l6_kd_onnx_int8",
    "minilm_kd_int8_gather_only_pc_rr": "minilm_l6_kd_onnx_int8_embedding_only",
    "distilmbert_kd_onnx_fp32": "distilmbert_kd_onnx_fp32",
    "distilmbert_kd_onnx_int8": "distilmbert_kd_onnx_int8",
    "ft_gpt_word": "fasttext_gpt4o_word",
    "ft_gpt_subword": "fasttext_gpt4o_subword",
    "cascade_theta_0_8": "cascade_theta_0_8",
}

# evaluation sets: internal name -> folder of the released predictions
SETS = {"dev": "dev", "heldout": "heldout", "test": "test", "valid_en_silver": "english_section_sample"}
# key column of the released predictions of each set
SET_KEYS = {"dev": "document_id", "heldout": "url", "test": "doc_id", "valid_en_silver": "url"}

_SEEDED = re.compile(r"(.+)_s(\d+)$")


def public_name(name: str) -> str:
    """Public run name of an internal run name (public names are returned unchanged)."""
    if name in FIXED:
        return FIXED[name]
    m = _SEEDED.match(name)
    if m and m.group(1) in SEEDED:
        return f"{SEEDED[m.group(1)]}_seed{m.group(2)}"
    return name


def internal_name(public: str) -> str:
    """Internal run name of a public run name (internal names are returned unchanged)."""
    for k, v in FIXED.items():
        if v == public:
            return k
    m = re.match(r"(.+)_seed(\d+)$", public)
    if m:
        for k, v in SEEDED.items():
            if v == m.group(1):
                return f"{k}_s{m.group(2)}"
    return public
