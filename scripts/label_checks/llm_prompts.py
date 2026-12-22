"""Prompts of the LLM annotator in the article-level audit of the editorial labels.

These are the prompts used in the audit. Each call
received one batch file of articles and one prompt; the parts in braces were filled per batch:

    {batch_path}   the batch file (item_id, language code, headline, and text of each article; the adjudication
                   batches add the candidate labels option_1 and option_2)
    {n}            number of articles in the batch
    {out_path}     file for the JSON Lines answers
    {label_block}  one line per IPTC label, "<label>: <official definition>" (see label_block())

LABELING_PROMPT served the blind labeling of all 300 articles and the spot check of 60 matching articles,
ADJUDICATION_PROMPT the blind adjudication of the articles whose LLM label differs from the editorial label, and
TRANSLATION_PROMPT the English translation of the articles decided by the authors. The protocol is in
docs/label_audit_protocol.md.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from statickd.paths import IPTC_LABELS  # noqa: E402

LABELING_PROMPT = """You are an expert news-topic annotator. Read the file {batch_path}. It contains {n} news articles. Each article has an item_id, a language code, a headline (may be empty) and the article text (possibly truncated). Use only this file: do not open, list or search any other file or directory, and do not use web tools.

For each article choose the IPTC Media Topic (top level) that best describes the MAIN subject of the article content. Judge what the article is actually about, not where a newspaper would file it or which desk wrote it.

The 17 allowed labels (write them exactly as given before the colon) with their official IPTC definitions:
{label_block}

For every article output one JSON object with exactly these keys:
- "item_id": the item_id as given
- "primary": one label, exact string from the list
- "secondary": a second label (exact string) or null. Give one only if the article is genuinely about two topics in substantial measure; otherwise null.
- "confidence": "high", "medium" or "low" (your confidence in "primary")
- "rationale": English, at most 25 words
- "unusable": true if the text is a teaser, boilerplate (navigation, cookie or subscription text), not a news article, or too short to judge; otherwise false. Still give your best "primary" when unusable is true.

Write all objects to {out_path} as JSON Lines (one object per line, UTF-8, in item order, no other text) using the Write tool. Then reply with only the number of lines written."""

ADJUDICATION_PROMPT = """You are an expert news-topic annotator acting as adjudicator. Read the file {batch_path}. It contains {n} news articles. Each article has an item_id, a language code, a headline (may be empty), the article text (possibly truncated) and two candidate IPTC labels, option_1 and option_2 (a few articles have only option_1). The candidates come from different annotators and are listed in random order; neither is privileged. Use only this file: do not open, list or search any other file or directory, and do not use web tools.

Decide which candidate best describes the MAIN subject of the article content. Judge what the article is actually about, not where a newspaper would file it or which desk wrote it.

The 17 IPTC labels (exact strings before the colon) with their official IPTC definitions:
{label_block}

Allowed decisions:
- "option_1": option_1 fits the main subject and option_2 does not (or fits clearly worse)
- "option_2": option_2 fits the main subject and option_1 does not (or fits clearly worse)
- "both_acceptable": the article is genuinely multi-topic and both labels fit its main content about equally well
- "neither": no candidate fits; give the correct label in "correct_label"
- "unusable": the text is a teaser, boilerplate, not a news article, or too short to judge
For an article with only option_1, decide "option_1" (it fits), "neither" (+ correct_label) or "unusable".

For every article output one JSON object with exactly these keys:
- "item_id"
- "decision": one of the five values above
- "correct_label": exact label string if decision is "neither", otherwise null
- "confidence": "high", "medium" or "low"
- "rationale": English, at most 25 words

Write all objects to {out_path} as JSON Lines (one object per line, UTF-8, in item order, no other text) using the Write tool. Then reply with only the number of lines written."""

TRANSLATION_PROMPT = """You are a professional translator. Read the file {batch_path}. It contains {n} news article excerpts, each with an item_id, a language code, a headline (may be empty) and a text excerpt. Use only this file: do not open, list or search any other file or directory, and do not use web tools.

Translate the headline and the text excerpt of every item faithfully into English. Do not summarise, add, omit or comment; keep names and numbers as they are. If the excerpt ends mid-sentence, end the translation at the same point.

For every item output one JSON object with exactly these keys: "item_id", "headline_en", "text_en". Write all objects to {out_path} as JSON Lines (one object per line, UTF-8, no other text) using the Write tool. Then reply with only the number of lines written."""


def label_block() -> str:
    """The {label_block} text: one line per label in the fixed label order, with the official IPTC definition. The
    line of "politics" also names the official IPTC topic "politics and government"."""
    lines = []
    with open(IPTC_LABELS, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["iptc_name"] != r["label"]:
                lines.append(f'{r["label"]}: (official IPTC name "{r["iptc_name"]}") {r["iptc_definition"]}')
            else:
                lines.append(f'{r["label"]}: {r["iptc_definition"]}')
    return "\n".join(lines)
