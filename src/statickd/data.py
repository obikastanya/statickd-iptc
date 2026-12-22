"""Loaders for every dataset used in the study.

| name                    | content                                                           | labels                    |
|-------------------------|-------------------------------------------------------------------|---------------------------|
| EMMediaTopic train      | 20,000 news articles (ca, el, hr, sl)                             | GPT-4o + teacher logits   |
| EMMediaTopic dev        | 1,000 articles, never used to train the teacher                   | GPT-4o                    |
| CC-News train           | 109,842 articles, 69 languages (2019-2021)                        | teacher logits            |
| CC-News extra           | 156,157 further articles from the same training sites             | teacher logits            |
| CC-News held-out        | 13,549 articles (12,554 from sites absent from all training data) | teacher logits (fidelity) |
| test set                | 12,744 articles, 47 languages, 2024-2026 + public datasets        | human / editorial labels  |
| English section sample  | 754 English CC-NEWS articles outside the test set                 | editorial (section) labels|

Every loader reads the released data record (statickd.paths) unless the step that produces the file has been run
again locally, in which case the local output is read. Both have the same rows in the same order.
"""
import json

import numpy as np
import pandas as pd

from statickd.config import LABEL2ID, truncate_words
from statickd.paths import (CCNEWS_DIR, DISTILLATION_LOGITS_DIR, EMMEDIATOPIC_PATH,  # noqa: F401
                            ENGLISH_SECTION_SAMPLE, SILVER_VALIDITY_PATH, TEACHER_LABELS_DIR, TEST_MANIFEST,
                            TESTSET_DIR, UNIFIED_TEST_PATH)

DISTILLATION_SOURCES = ("emmediatopic", "ccnews", "ccnews_extra")


def distillation_file(name: str):
    """<name>.parquet with text and teacher logits: the local output of scripts/label_with_teacher.py when it
    exists, otherwise the released file (distillation_logits/ of the data record)."""
    local = TEACHER_LABELS_DIR / f"{name}.parquet"
    return local if local.exists() else DISTILLATION_LOGITS_DIR / f"{name}.parquet"


def load_emmediatopic(split: str | None = None) -> pd.DataFrame:
    """EMMediaTopic 1.0 (Kuzman & Ljubesic, 2025; CLARIN.SI 11356/1991).

    Columns: document_id, lang, text, label (GPT-4o), label_id, split. Texts are cut to 512 words. The released
    distillation data hold the same documents and texts; the original release is read only if they are missing.
    """
    released = distillation_file("emmediatopic")
    if released.exists():
        df = pd.read_parquet(released, columns=["document_id", "split", "text", "lang", "label", "label_id"])
        df["label_id"] = df["label_id"].astype(int)
    else:
        df = pd.read_json(EMMEDIATOPIC_PATH, lines=True).rename(columns={"GPT-IPTC-label": "label"})
        df["text"] = df["text"].map(truncate_words)
        df["label_id"] = df["label"].map(LABEL2ID)
    if split is not None:
        df = df[df["split"] == split].reset_index(drop=True)
    return df


def load_distillation_pool(sources: tuple[str, ...] = DISTILLATION_SOURCES) -> pd.DataFrame:
    """Unlabelled (teacher-labelled) training documents for the students.

    sources: 'emmediatopic' (EMMediaTopic train split), 'ccnews' (CC-News train),
    'ccnews_extra' (additional CC-News documents). The EMMediaTopic dev split is never included.
    Columns: text, lang, source, domain, gpt_label_id (-1 outside EMMediaTopic), teacher_logits.
    """
    frames = []
    if "emmediatopic" in sources:
        emm = pd.read_parquet(distillation_file("emmediatopic"))
        emm = emm[emm["split"] == "train"]
        frames.append(pd.DataFrame({"text": emm["text"], "lang": emm["lang"], "source": "emmediatopic",
                                    "domain": "emmediatopic", "gpt_label_id": emm["label_id"],
                                    "teacher_logits": emm["teacher_logits"]}))
    for source, file in (("ccnews", "ccnews_train"), ("ccnews_extra", "ccnews_train_extra")):
        if source in sources:
            cc = pd.read_parquet(distillation_file(file))
            frames.append(pd.DataFrame({"text": cc["text"], "lang": cc["lang"], "source": source,
                                        "domain": cc["domain"], "gpt_label_id": -1,
                                        "teacher_logits": cc["teacher_logits"]}))
    return pd.concat(frames, ignore_index=True)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z -= z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=-1, keepdims=True)


def teacher_probs(df: pd.DataFrame, temperature: float = 1.0) -> np.ndarray:
    """Teacher distribution softened with temperature tau: softmax(z / tau)."""
    return softmax(np.stack(df["teacher_logits"].to_numpy()), temperature)


def load_ccnews_heldout() -> pd.DataFrame:
    """CC-News documents from news sites never seen in training; label = teacher prediction.

    The released file marks the 12,554 documents used to measure agreement with the teacher
    (in_heldout_evaluation)."""
    return pd.read_parquet(distillation_file("ccnews_heldout"))


def load_unified_test() -> pd.DataFrame:
    """The multilingual IPTC test set (12,744 articles).

    Read from the released manifest (which holds the texts), or from the locally built or rebuilt
    data/processed/testset_jsonld/unified_test.jsonl when the manifest is missing.
    Columns: doc_id, source, label_origin, lang, label, label_id, original_label, section_names (CC-NEWS: the
    ;-separated list of section and breadcrumb names), text, url, domain, ...
    """
    if TEST_MANIFEST.exists():
        df = pd.read_csv(TEST_MANIFEST, dtype=str, keep_default_na=False)
        df["label_id"] = df["label_id"].astype(int)
        df["n_words"] = df["n_words"].astype(int)
        return df
    df = pd.read_json(UNIFIED_TEST_PATH, lines=True, dtype={"doc_id": str, "domain": str, "url": str})
    df["domain"] = df["domain"].fillna("")
    df["url"] = df["url"].fillna("")
    # CC-NEWS: source_label is the JSON list of section names; the manifest keeps it as a ;-separated list
    is_cc = df["source"] == "ccnews_jsonld"
    df["section_names"] = ""
    df.loc[is_cc, "section_names"] = df.loc[is_cc, "source_label"].map(
        lambda s: ";".join(n.replace(";", ",") for n in json.loads(s)))
    return df.rename(columns={"source_label": "original_label"})


def load_english_section_sample() -> pd.DataFrame:
    """754 English CC-NEWS articles with section labels that are not in the test set (comparison of label origins).

    Columns: sample_id, lang, label, label_id, original_label, url, domain, text, ..."""
    if ENGLISH_SECTION_SAMPLE.exists():
        df = pd.read_csv(ENGLISH_SECTION_SAMPLE, dtype=str, keep_default_na=False)
        df["label_id"] = df["label_id"].astype(int)
        return df
    return pd.read_json(SILVER_VALIDITY_PATH, lines=True).rename(columns={"source_label": "original_label"})


def site_clusters(df: pd.DataFrame) -> np.ndarray:
    """Sampling cluster of every test article: its news site, or its source dataset when the dataset
    has no URLs. Used by the site-cluster bootstrap."""
    domain = df["domain"].fillna("").astype(str)
    return np.where(domain.eq(""), "src:" + df["source"].astype(str), domain)
