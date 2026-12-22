"""Training of Stage 1 and of the folded linear Model2Vec classifier, side by side (Table S2).

Both models start from the same embeddings, use the same articles, and are folded into the same format. The settings of
Stage 1 come from the configuration stored with the Stage 1 model. The settings of Model2Vec are read from the installed
library (pip install -r requirements-research.txt), because the classifier is trained with the library defaults except
for the linear head and the disabled normalization.

Usage (from the project root): python scripts/analyses/training_recipe_differences.py
Output: results/analyses/training_recipe_differences.json
"""
import argparse
import inspect
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import pandas as pd  # noqa: E402

from statickd import comparisons as cmp  # noqa: E402
from statickd.data import load_distillation_pool  # noqa: E402
from statickd.paths import STAGE1_MODEL  # noqa: E402


def run() -> dict:
    import model2vec
    from model2vec.train import StaticModelForClassification, base, trainer

    stage1 = json.loads((STAGE1_MODEL / "meta.json").read_text(encoding="utf8"))
    c = stage1["config"]
    fit = {k: v.default for k, v in inspect.signature(StaticModelForClassification.fit).parameters.items()
           if v.default is not inspect.Parameter.empty}
    schedule = " ".join(re.search(r"ReduceLROnPlateau\((.*?)\)", inspect.getsource(trainer), re.S).group(1).split())
    articles = len(load_distillation_pool())
    n_train = int(articles * (1 - fit["test_size"]))
    batch = int(min(max(1, (n_train / 30) // 32), 16)) * 32        # rule of the library for batch_size=None
    learned_weights = "torch.sigmoid(w)" in inspect.getsource(base)
    rows = [
        ("Supervision", f"full teacher distribution, KL with tau={c['temperature']:g}", "top teacher label, cross-entropy"),
        ("Optimizer", f"SparseAdam on embeddings (lr {c['lr_emb']:g}), AdamW on head (lr {c['lr_head']:g}, weight decay 1e-4)",
         f"Adam on all parameters (lr {fit['learning_rate']:g})"),
        ("Learning-rate schedule", "constant", f"ReduceLROnPlateau({schedule})"),
        ("Epochs and stopping", f"{c['epochs']} epochs, best by agreement on a {c['val_fraction']:.0%} split",
         f"early stopping (patience {fit['early_stopping_patience']}) on accuracy of a {fit['test_size']:.0%} split, "
         f"max_epochs={fit['max_epochs']}"),
        ("Batch size", str(c["batch_size"]), f"automatic: {batch} for {n_train:,} training articles"),
        ("Regularization", f"vector dropout {c['dropout']:g}, token dropout {c['token_dropout']:g}", "none"),
        ("Pooling", "unweighted mean of token rows", "mean weighted by a learned sigmoid(w) per token" if learned_weights else "mean"),
        ("Input length", f"first {stage1['max_tokens']:,} tokens, unknown tokens removed", "first 512 tokens"),
        ("Shared", f"{c['base']}, {articles:,} articles, linear head without normalization, folded table, mean of "
                   f"{len(stage1['ensemble_of'])} seeds", "same"),
    ]
    return {"model2vec_version": model2vec.__version__, "rows": [dict(zip(("aspect", "stage1", "model2vec_linear"), r)) for r in rows]}


def tables(res: dict) -> dict[str, pd.DataFrame]:
    return {"recipe": pd.DataFrame(res["rows"]).set_index("aspect")}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    result = run()
    cmp.publish("training_recipe_differences", result, tables(result))
