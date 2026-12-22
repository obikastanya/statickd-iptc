"""Stage 2 of StaticKD: vocabulary folding of a token-logit table.

Input: the token-logit table T of Stage 1 (one row of 17 topic scores per token piece) and the Unigram tokenizer with the
log probability l(p) of every piece. Stage 2 reads no text and trains nothing. It runs on one CPU core in about a minute.

1. Backoff error. Without piece p, the tokenizer splits the same characters into shorter pieces s_1, ..., s_m. This
   backoff segmentation is the most probable segmentation that does not use p. The residual is the part of row T_p that
   the shorter pieces do not reproduce, and the backoff error is its length:

       r_p = T_p - mean_j T_{s_j},      eps(p) = || r_p ||_2

2. Selection within writing scripts. The importance of a piece is its expected backoff error, in logarithmic form
   l(p) + log eps(p). Every piece with more than one character belongs to the Unicode script of its first letter. Each
   script keeps the same share q of its pieces, and the most important ones are kept. Quotas are rounded with the
   largest-remainder method. All single characters and special tokens are kept, so every text can still be segmented.

3. Absorption. Each removed piece p is segmented with the kept pieces only. Its residual r_p moves to the pieces that
   replace it, where c_ps counts how often piece s occurs in the segmentation of p and P = exp(l):

       T_s <- T_s + sum_p c_ps P(p) r_p / ( P(s) + sum_p c_ps P(p) )

`fold_vocabulary` runs the three steps on a saved model. `prune_by_frequency` is the comparison method: it keeps the
pieces that occur most often in the distillation data. The other selection scores (`SCORES`), one ranking over all
scripts, and the version without absorption are the variants of the ablation study.
"""
from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

N_PIECES = 335_441         # vocabulary size of StaticKD
SPECIAL_IDS = (0, 1)       # [PAD], [UNK]
_NO_PATH = -1e18

# selection scores: name -> description stored with the model
SCORES = {
    "expected_backoff_error": "expected backoff error: log probability + log backoff error",
    "probability_and_row_deviation": "log probability + log row deviation",
    "probability": "log probability",
    "row_deviation": "log row deviation",
}


# ----------------------------------------------------------------------------- vocabulary
def script_of(piece: str) -> str:
    """Unicode script of the first letter of a piece (first word of its Unicode name); COMMON without letters."""
    for ch in piece.lstrip("▁"):
        if unicodedata.category(ch).startswith("L"):
            name = unicodedata.name(ch, "")
            if not name:
                return "OTHER"
            word = name.split()[0]
            return "JAPANESE" if word in ("HIRAGANA", "KATAKANA") else word
    return "COMMON"


@dataclass
class Vocab:
    """The pieces of a Unigram tokenizer with their log probabilities and scripts."""

    pieces: list[str]
    scores: np.ndarray          # log probability of every piece
    single: np.ndarray          # True for single characters (after the word-boundary marker) and special tokens
    script: np.ndarray          # script name of every piece
    max_length: int

    @classmethod
    def from_tokenizer_json(cls, path: Path) -> "Vocab":
        vocab = json.loads(Path(path).read_text(encoding="utf8"))["model"]["vocab"]
        pieces = [p for p, _ in vocab]
        single = np.array([len(p.lstrip("▁")) <= 1 for p in pieces])
        single[list(SPECIAL_IDS)] = True
        return cls(pieces, np.array([s for _, s in vocab], dtype=np.float64), single,
                   np.array([script_of(p) for p in pieces], dtype=object), max(len(p) for p in pieces))

    @property
    def multi(self) -> np.ndarray:
        """Ids of the pieces with more than one character."""
        return np.flatnonzero(~self.single)


def segment(text: str, lookup: dict, max_length: int, exclude: int | None = None) -> list[int] | None:
    """Most probable segmentation of `text` (Viterbi algorithm) with the pieces in `lookup` (piece -> (id, score)).
    `exclude` is the id of a piece that may not be used. Returns None if no segmentation exists."""
    n = len(text)
    best = [_NO_PATH] * (n + 1)
    back = [(-1, -1)] * (n + 1)
    best[0] = 0.0
    for end in range(1, n + 1):
        top, arg = _NO_PATH, (-1, -1)
        for start in range(max(0, end - max_length), end):
            if best[start] == _NO_PATH:
                continue
            hit = lookup.get(text[start:end])
            if hit is None or hit[0] == exclude:
                continue
            value = best[start] + hit[1]
            if value > top:
                top, arg = value, (start, hit[0])
        best[end], back[end] = top, arg
    if best[n] == _NO_PATH:
        return None
    out, end = [], n
    while end > 0:
        start, piece = back[end]
        out.append(piece)
        end = start
    return out[::-1]


def backoff_segmentations(vocab: Vocab, ids: np.ndarray, allowed: np.ndarray | None = None) -> list[list[int] | None]:
    """Segmentation of each piece in `ids` without the piece itself, using only the pieces marked in `allowed`."""
    allowed = np.ones(len(vocab.pieces), bool) if allowed is None else allowed
    lookup = {vocab.pieces[i]: (i, vocab.scores[i]) for i in np.flatnonzero(allowed) if i not in SPECIAL_IDS}
    return [segment(vocab.pieces[i], lookup, vocab.max_length, exclude=int(i)) for i in ids]


# ----------------------------------------------------------------------------- backoff error and selection scores
def residuals(table: np.ndarray, ids: np.ndarray, segmentations: list) -> tuple[np.ndarray, np.ndarray]:
    """Residual r_p of every piece in `ids` and its length eps(p) (NaN where no segmentation exists)."""
    r = np.zeros((len(ids), table.shape[1]), np.float64)
    eps = np.full(len(ids), np.nan)
    for k, (i, seg) in enumerate(zip(ids, segmentations)):
        if seg:
            r[k] = table[i] - table[seg].mean(0)
            eps[k] = float(np.linalg.norm(r[k]))
    return r, eps


def backoff_errors(table: np.ndarray, vocab: Vocab, segmentations: list) -> np.ndarray:
    """eps(p) of every piece; NaN for single characters and for pieces without a backoff segmentation."""
    eps = np.full(len(vocab.pieces), np.nan)
    eps[vocab.multi] = residuals(table, vocab.multi, segmentations)[1]
    return eps


def row_deviation(table: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """D(p) = || T_p - t ||_2, where t is the mean row of the table weighted by the probabilities of the pieces."""
    p = np.exp(scores - scores.max())
    mean = (p[:, None] * table).sum(0) / p.sum()
    return np.linalg.norm(table - mean, axis=1)


def _log(x: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(x, 1e-12))   # a floor for identical rows


def selection_score(name: str, table: np.ndarray, vocab: Vocab, segmentations: list) -> np.ndarray:
    """Importance of every piece under one of the scores in SCORES."""
    if name == "expected_backoff_error":
        return vocab.scores + _log(np.nan_to_num(backoff_errors(table, vocab, segmentations), nan=0.0))
    if name == "probability_and_row_deviation":
        return vocab.scores + _log(row_deviation(table, vocab.scores))
    if name == "probability":
        return vocab.scores
    if name == "row_deviation":
        return _log(row_deviation(table, vocab.scores))
    raise ValueError(f"unknown selection score: {name}")


# ----------------------------------------------------------------------------- selection
def select(vocab: Vocab, score: np.ndarray, n_pieces: int, per_script: bool = True,
           always_keep: np.ndarray | None = None) -> np.ndarray:
    """Boolean mask of the kept pieces. Single characters, special tokens, and `always_keep` are always kept. The other
    places go to the pieces with the highest score, either within quotas per script or in one ranking."""
    keep = vocab.single.copy()
    if always_keep is not None:
        keep |= always_keep
    candidates = np.flatnonzero(~keep)
    share = (n_pieces - keep.sum()) / len(candidates)
    if not 0 <= share <= 1:
        raise ValueError(f"n_pieces must lie between {int(keep.sum()):,} and {len(keep):,}")
    if not per_script:
        order = candidates[np.argsort(-score[candidates], kind="stable")]
        keep[order[:int(round(share * len(candidates)))]] = True
        return keep
    scripts = vocab.script[candidates]
    names, counts = np.unique(scripts, return_counts=True)
    exact = share * counts
    quota = np.floor(exact).astype(int)
    rest = int(round(share * len(candidates))) - quota.sum()
    quota[np.argsort(-(exact - quota), kind="stable")[:rest]] += 1     # largest remainders
    for name, k in zip(names, quota):
        group = candidates[scripts == name]
        keep[group[np.argsort(-score[group], kind="stable")][:k]] = True
    return keep


# ----------------------------------------------------------------------------- absorption
def absorb(table: np.ndarray, vocab: Vocab, keep: np.ndarray) -> tuple[np.ndarray, int]:
    """Table with the residuals of the removed pieces added to the pieces that replace them, and the number of rows
    that changed."""
    removed = np.flatnonzero(~keep)
    segmentations = backoff_segmentations(vocab, removed, allowed=keep)
    r, _ = residuals(table, removed, segmentations)
    probability = np.exp(vocab.scores)
    numerator = np.zeros_like(table, dtype=np.float64)
    mass = np.zeros(len(table), np.float64)
    for k, (p, seg) in enumerate(zip(removed, segmentations)):
        for s in seg or ():
            numerator[s] += probability[p] * r[k]
            mass[s] += probability[p]
    changed = mass > 0
    new = table.astype(np.float64).copy()
    new[changed] += numerator[changed] / (probability[changed] + mass[changed])[:, None]
    return new, int(changed.sum())


# ----------------------------------------------------------------------------- complete procedures
def _write(source: Path, out: Path, keep: np.ndarray, table: np.ndarray, name: str, folding: dict) -> Path:
    """Save the kept rows and the tokenizer with the kept pieces (original order and log probabilities)."""
    spec = json.loads((source / "tokenizer.json").read_text(encoding="utf8"))
    vocab = spec["model"]["vocab"]
    ids = np.flatnonzero(keep)
    spec["model"]["vocab"] = [vocab[i] for i in ids]
    spec["model"]["unk_id"] = int(np.searchsorted(ids, spec["model"]["unk_id"]))
    spec["added_tokens"] = [t for t in spec.get("added_tokens", []) if t["id"] in SPECIAL_IDS]
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "model.npz", token_table=table[ids].astype(np.float16), bias=np.load(source / "model.npz")["bias"])
    (out / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf8")
    Tokenizer.from_file(str(out / "tokenizer.json"))     # fails if the file is not a valid tokenizer
    old = json.loads((source / "meta.json").read_text(encoding="utf8"))
    meta = {"model": name, **{k: v for k, v in old.items() if k not in ("model", "vocab_size", "config")},
            "vocab_size": int(len(ids)), "vocabulary_folding": folding}
    if "config" in old:
        meta["config"] = old["config"]
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf8")
    return out


class Stage1Table:
    """A Stage 1 model prepared for vocabulary folding. The backoff segmentations depend only on the tokenizer, so one
    object can build many variants, and `segmentations` can be shared between tables with the same tokenizer."""

    def __init__(self, path: str | Path, vocab: Vocab | None = None, segmentations: list | None = None):
        self.path = Path(path)
        self.vocab = vocab or Vocab.from_tokenizer_json(self.path / "tokenizer.json")
        self.table = np.load(self.path / "model.npz")["token_table"].astype(np.float32)
        self.segmentations = segmentations or backoff_segmentations(self.vocab, self.vocab.multi)
        self.always_keep = np.zeros(len(self.vocab.pieces), bool)
        self.always_keep[self.vocab.multi[[s is None for s in self.segmentations]]] = True

    def _finish(self, out: Path, keep: np.ndarray, absorption: bool, name: str, folding: dict) -> Path:
        table = self.table
        if absorption:
            table, folding["updated_rows"] = absorb(self.table, self.vocab, keep)
        return _write(self.path, Path(out), keep, table, name, folding)

    def fold(self, out: str | Path, n_pieces: int = N_PIECES, score: str = "expected_backoff_error",
             per_script: bool = True, absorption: bool = True, name: str = "StaticKD (Stage 1 and Stage 2)") -> Path:
        """Vocabulary folding to `n_pieces` pieces. The defaults give StaticKD."""
        keep = select(self.vocab, selection_score(score, self.table, self.vocab, self.segmentations), n_pieces,
                      per_script, self.always_keep)
        fixed = int((self.vocab.single | self.always_keep).sum())
        share = (n_pieces - fixed) / (len(keep) - fixed)
        return self._finish(out, keep, absorption, name,
                            {"input": self.path.name, "input_vocab_size": len(keep),
                             "kept_share_of_multi_character_pieces": round(share, 3), "score": SCORES[score],
                             "quotas_per_script": per_script, "absorption": absorption})

    def prune_by_frequency(self, out: str | Path, counts: np.ndarray, n_pieces: int = N_PIECES,
                           absorption: bool = False, name: str = "Frequency pruning of the Stage 1 table") -> Path:
        """Comparison method: keep the pieces with the highest count in the distillation data (see
        statickd.student.token_counts). The tokenizer probability breaks ties."""
        rank = np.argsort(np.argsort(self.vocab.scores, kind="stable"), kind="stable") / len(counts)
        keep = select(self.vocab, counts + 0.5 * rank, n_pieces, per_script=False, always_keep=self.always_keep)
        return self._finish(out, keep, absorption, name,
                            {"input": self.path.name, "input_vocab_size": len(keep),
                             "score": "count in the distillation data", "quotas_per_script": False,
                             "absorption": absorption})


def fold_vocabulary(stage1: str | Path, out: str | Path, n_pieces: int = N_PIECES, **options) -> Path:
    """Stage 2 on a saved Stage 1 model. Options as in Stage1Table.fold."""
    return Stage1Table(stage1).fold(out, n_pieces, **options)
