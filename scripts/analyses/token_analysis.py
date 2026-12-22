"""Tokens behind the predictions (Sections 6.4 and 6.9, Table S14).

* Share of single-character tokens and of rarely seen pieces in the four Indian languages and in English, before the
  vocabulary reduction, after Stage 2, and after frequency pruning.
* Predictions with only the 10% most specific tokens of each article, or with a random 10%. The specificity of a token is
  the largest distance between one of its 17 scores and the mean of the other 16.
* Pieces with the highest topic score relative to the mean of their row, among pieces that occur in at least 20
  distillation articles of a language, and the largest contributions to the prediction of one held-out article.

The first run counts the tokens of the distillation data, which takes a few minutes. The counts are then cached.

Usage (from the project root): python scripts/analyses/token_analysis.py
Output: results/analyses/token_analysis.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import tempfile  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from statickd import comparisons as cmp  # noqa: E402
from statickd import evaluation as ev  # noqa: E402
from statickd import vocab_folding as vf  # noqa: E402
from statickd.config import LABELS, NUM_LABELS  # noqa: E402
from statickd.data import load_distillation_pool  # noqa: E402
from statickd.paths import STAGE1_MODEL, STATICKD_MODEL  # noqa: E402
from statickd.student import StaticKDModel, encode, token_counts  # noqa: E402

LANGUAGES = ["en", "id", "sw", "ar", "hi", "el", "ru"]
TOPICS = ["sport", "politics", "economy, business and finance", "health", "crime, law and justice", "weather"]
MIN_ARTICLES, MAX_ARTICLES, N_TOP = 20, 2000, 5
MIN_COUNT = 10


def pieces_of(tokenizer) -> dict[int, str]:
    return {i: p for p, i in tokenizer.get_vocab().items()}


def tokens_after_reduction() -> dict:
    test = ev.eval_set("test")
    counts = token_counts(STAGE1_MODEL)
    out = {"single_character_share": {}, "rare_piece_share": {}}
    with tempfile.TemporaryDirectory() as tmp:
        frequency = vf.Stage1Table(STAGE1_MODEL).prune_by_frequency(Path(tmp) / "frequency", counts, absorption=False)
        for name, path in (("Stage 1", STAGE1_MODEL), ("StaticKD", STATICKD_MODEL), ("frequency pruning", frequency)):
            model = StaticKDModel(path)
            single = np.zeros(len(model.table), bool)
            for i, p in pieces_of(model.tokenizer).items():
                single[i] = len(p.lstrip("▁")) <= 1
            for group, langs in (("four Indian languages", cmp.INDIAN_LANGUAGES), ("English", ("en",))):
                texts = test.loc[test["lang"].isin(langs), "text"].tolist()
                ids = np.concatenate(encode(model.tokenizer, texts, model.max_tokens))
                out["single_character_share"].setdefault(group, {})[name] = float(single[ids].mean())
            del model
    model = StaticKDModel(STAGE1_MODEL)
    for lang in cmp.INDIAN_LANGUAGES:
        ids = np.concatenate(encode(model.tokenizer, test.loc[test["lang"] == lang, "text"].tolist(), model.max_tokens))
        out["rare_piece_share"][lang] = float((counts[ids] < MIN_COUNT).mean())
    indian = test["lang"].isin(cmp.INDIAN_LANGUAGES).to_numpy()
    top = Counter(ev.load_pred(f"frequency_pruning_{vf.N_PIECES}", "test")[indian].tolist()).most_common(2)
    out["frequency_pruning_predictions"] = {"articles": int(indian.sum()), "in_two_topics": sum(n for _, n in top),
                                            "topics": {LABELS[k]: n for k, n in top}}
    out["same_topic_as_stage1"] = cmp.accuracy(ev.load_pred(cmp.STAGE1, "test"), ev.load_pred(cmp.STATICKD, "test"))
    return out


def specific_tokens(model: StaticKDModel) -> dict:
    table, bias = model.table.astype(np.float32), model.bias.astype(np.float32)
    specificity = (table - (table.sum(1, keepdims=True) - table) / (NUM_LABELS - 1)).max(1)
    test = ev.eval_set("test")
    y, rng = test["y"].to_numpy(), np.random.default_rng(0)
    chosen, random = [], []
    ids = encode(model.tokenizer, test["text"].tolist(), model.max_tokens)
    for i in ids:
        n = max(1, int(round(0.10 * len(i))))
        chosen.append(i[np.argsort(-specificity[i], kind="stable")[:n]])
        random.append(rng.choice(i, size=n, replace=False))
    f1 = lambda selection: ev.macro_f1(y, [(table[i].mean(0) + bias).argmax() for i in selection])  # noqa: E731
    return {"all tokens": f1(ids), "10% most specific": f1(chosen), "random 10%": f1(random), "mean tokens in 10%": float(np.mean([len(i) for i in chosen]))}


def topic_pieces(model: StaticKDModel) -> dict:
    table = model.table.astype(np.float32)
    relative = table - table.mean(1, keepdims=True)
    piece = pieces_of(model.tokenizer)
    pool, held = load_distillation_pool(), ev.eval_view("heldout")
    rng, out = np.random.default_rng(0), {}
    for lang in ("en", "id", "ar", "hi", "el", "sw", "ru"):       # this order fixes the random samples of the published table
        texts = pool.loc[pool["lang"] == lang, "text"].tolist()
        if len(texts) > MAX_ARTICLES:
            texts = [texts[i] for i in rng.choice(len(texts), MAX_ARTICLES, replace=False)]
        articles = Counter()
        for ids in encode(model.tokenizer, texts):
            articles.update(set(ids.tolist()))
        candidates = np.array([t for t, n in articles.items() if n >= MIN_ARTICLES and len(piece[t].lstrip("▁")) >= 3])
        out[lang] = {"pieces": {t: [piece[int(k)].lstrip("▁") for k in candidates[np.argsort(-relative[candidates, LABELS.index(t)])[:N_TOP]]] for t in TOPICS}}
        for _, row in held[held["lang"] == lang].iterrows():       # the first held-out article that is classified correctly
            ids = encode(model.tokenizer, [row["text"]])[0]
            k = int((table[ids].mean(0) + model.bias).argmax())
            if k == int(row["y"]):
                parts = Counter()
                for t in ids.tolist():
                    parts[t] += float(table[t, k]) / len(ids)
                out[lang]["article"] = {"topic": LABELS[k], "tokens": len(ids), "contributions": [[piece[t].lstrip("▁"), v] for t, v in parts.most_common(8)]}
                break
    return {lang: out[lang] for lang in LANGUAGES}


def run() -> dict:
    model = StaticKDModel(STATICKD_MODEL)
    return {"after_reduction": tokens_after_reduction(), "specific_tokens": specific_tokens(model), "topic_pieces": topic_pieces(model)}


def tables(res: dict) -> dict[str, pd.DataFrame]:
    p = res["topic_pieces"]
    return {"single_character_share": pd.DataFrame(res["after_reduction"]["single_character_share"]).T.round(3),
            "rare_piece_share": pd.DataFrame({"share of tokens seen fewer than 10 times": res["after_reduction"]["rare_piece_share"]}).round(3),
            "specific_tokens": pd.DataFrame({"value": res["specific_tokens"]}).round(3),
            "topic_pieces": pd.DataFrame({lang: {t: ", ".join(v[:3]) for t, v in r["pieces"].items()} for lang, r in p.items()}).T,
            "contributions": pd.DataFrame([{"lang": lang, "topic": r["article"]["topic"], "tokens": r["article"]["tokens"],
                                            "largest contributions": ", ".join(f"{t} ({v:+.3f})" for t, v in r["article"]["contributions"])}
                                           for lang, r in p.items()]).set_index("lang")}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    result = run()
    cmp.publish("token_analysis", result, tables(result))
    print({k: result["after_reduction"][k] for k in ("frequency_pruning_predictions", "same_topic_as_stage1")})
