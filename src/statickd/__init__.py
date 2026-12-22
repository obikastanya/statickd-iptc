"""StaticKD: distilling a multilingual IPTC news topic classifier into a two-stage folded token-logit table for CPU inference.

Stage 1 distills a multilingual XLM-R-large teacher into static embeddings with a linear head and folds the head into a
table with 17 topic scores per token piece. Stage 2 folds the vocabulary: it removes one third of the pieces and adds
their residuals to the shorter pieces that replace them. Inference needs only NumPy and `tokenizers`.

    from statickd import StaticKDModel
    model = StaticKDModel.load("data/zenodo/models/statickd")
    model.predict_labels(["The central bank raised interest rates by 50 basis points ..."])
"""
from statickd.config import LABELS, NUM_LABELS  # noqa: F401
from statickd.student import StaticKDModel  # noqa: F401

__version__ = "1.0.0"
