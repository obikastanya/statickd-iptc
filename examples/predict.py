"""Standalone StaticKD inference: only `numpy` and `tokenizers` are needed.

    python examples/predict.py                                 # demo sentences
    python examples/predict.py "Text of an article ..."
    python examples/predict.py --model <folder> "Text of an article ..."

The default model is StaticKD in data/zenodo/models/statickd of the data record (or below the folder in STATICKD_DATA).

A model folder holds model.npz (token_table, bias), tokenizer.json, and meta.json (labels, max_tokens).
The logits of a document are the mean of the table rows of its tokens plus a bias:
    logits(d) = mean_i T[t_i] + b
The input should be the title and body of an article (the first 512 words are enough).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path(os.environ.get("STATICKD_DATA", ROOT / "data" / "zenodo")) / "models" / "statickd"


class StaticKD:
    def __init__(self, path):
        path = Path(path)
        data = np.load(path / "model.npz")
        self.table, self.bias = data["token_table"], data["bias"]
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        meta = json.loads((path / "meta.json").read_text(encoding="utf8"))
        self.labels, self.max_tokens = meta["labels"], int(meta.get("max_tokens", 1024))
        self.unk = next((self.tokenizer.token_to_id(t) for t in ("[UNK]", "<unk>")
                         if self.tokenizer.token_to_id(t) is not None), None)

    def logits(self, texts):
        """(n, 17) logits. Special tokens are not added and unknown pieces are dropped."""
        rows = []
        for enc in self.tokenizer.encode_batch(list(texts), add_special_tokens=False):
            ids = np.asarray(enc.ids[:self.max_tokens], dtype=np.int64)
            if self.unk is not None:
                ids = ids[ids != self.unk]
            if len(ids) == 0:
                ids = np.zeros(1, dtype=np.int64)
            rows.append(self.table[ids].mean(axis=0, dtype=np.float32))
        return np.stack(rows) + self.bias

    def predict_proba(self, texts):
        z = self.logits(texts)
        z = np.exp(z - z.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)

    def predict(self, texts):
        return [self.labels[i] for i in self.logits(texts).argmax(axis=1)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("texts", nargs="*")
    args = parser.parse_args()
    texts = args.texts or ["The national team won the World Cup final 2-1 after extra time.",
                           "Bank Indonesia menaikkan suku bunga acuan untuk menahan inflasi.",
                           "Heavy rain and strong winds are expected across the region tomorrow."]
    if not (Path(args.model) / "model.npz").exists():
        raise SystemExit(f"No model found in {args.model}. Download the data record into data/zenodo/ "
                         "(see data/README.md) or pass --model with a model folder.")
    model = StaticKD(args.model)
    for text, label, p in zip(texts, model.predict(texts), model.predict_proba(texts).max(axis=1)):
        print(f"{label} ({p:.2f}) <- {text[:80]}")
