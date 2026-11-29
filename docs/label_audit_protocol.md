# Article-level audit of the editorial labels: protocol

This protocol was fixed before the sample was drawn. Sections 1 to 10 give the procedure as specified. Section 11
lists the deviations and additions that were recorded afterwards.

The labels and decisions of the audit are released in `annotations/article_audit/` of the data record:

| File | Content |
|---|---|
| `audit_items.csv` | one row per audited article: editorial label, blind LLM labels, comparison, spot check, adjudication, author decision, pre-specified and final status, final labels |
| `llm_adjudication.csv` | blind adjudication of the articles whose LLM label differs from the editorial label |
| `spot_check_llm_labels.csv` | second blind LLM label of the spot-checked articles |
| `author_decisions.csv` | the cases decided by the authors |
| `posthoc_recheck.csv` | the post-hoc recheck (Section 11) |
| `estimates.csv` | strict and lenient shares per source and overall |

`scripts/label_checks/article_audit.py` recomputes every number of the audit from these files,
`scripts/label_checks/draw_samples.py` draws the sample again, and `scripts/label_checks/llm_prompts.py` holds the
LLM prompts.

## 1. Purpose and population

Editorial labels are the news-site sections (JSON-LD `articleSection`) and the publisher categories of the public
datasets. They were mapped to the 17 top-level IPTC Media Topics through a mapping table of section and category
names. Only the mapping table was checked by people. The audit measures, on a random sample of articles, how often
the mapped editorial label names the main topic of the article. Nothing is removed from the test set; the audit
only reports numbers.

- Data: the test set of 12,744 articles (`testset_manifest/test_manifest.csv` of the data record).
- Audit population: the articles with `label_origin` `publisher_section_jsonld` or `publisher_category` (8,650
  articles). The strata are the sources: ccnews_jsonld (6,050), l3cube_indic (2,361), bangla_plos (139), and
  indonews (100).
- Labels are the 17 strings of `statickd.config.LABELS`. The label `politics` is the IPTC topic whose official name
  is "politics and government". The definitions are the official IPTC definitions of the level-1, non-retired
  concepts (`src/statickd/testset/iptc_reference/mediatopic_en-GB.json`; the same definitions are in
  `testset_manifest/iptc_labels.csv` of the data record).

## 2. Sample

- Generator: `numpy.random.default_rng(20261118)`.
- Stratified by source with fixed sizes: ccnews_jsonld 200, l3cube_indic 70, bangla_plos 15, indonews 15 (300 in
  total). Within each stratum, processed in this order, the articles are sorted by `doc_id` and drawn without
  replacement with `rng.choice`.
- The 300 drawn articles are shuffled with the same generator and numbered A001 to A300 in the shuffled order, so
  the item number carries no information on source or label.
- The answer key (item number, doc_id, source, language, editorial label, section name, URL) is written straight to
  a file. It is neither printed nor read by the person running the LLM calls before the blind labels of Section 4
  exist.

## 3. Blind input

- Each item consists of the item number, the language code, the headline, and the text. The text is the test-set
  text cut with `statickd.config.truncate` (the first 512 whitespace words, or the first 2,000 characters for ja,
  zh, th, my, km, and lo), which is the model input. Nothing else is removed.
- The LLM receives plain-text batch files rendered from these items, with long lines wrapped for readability. Each
  LLM instance is told the path of its own batch file only.
- Blindness: no LLM instance receives the editorial label, the section name, the source, the URL, the domain, the
  doc_id, or any hint of which candidate label came from the news site. Every labeling, adjudication, spot-check,
  and translation call uses a fresh instance of the LLM (Claude Opus 5.5).

## 4. Blind labeling (Annotator A)

- The items, in item order, are split into batches of at most 50 items and at most 80,000 characters of text,
  whichever limit is reached first. Each batch goes to a fresh LLM instance; the batches run in parallel.
- Validation of the output: one valid JSON object per line, every item of the batch exactly once, `primary` and a
  non-null `secondary` among the 17 labels (the string "politics and government" is normalised to `politics`),
  `secondary` different from `primary` (otherwise set to null), confidence `high`, `medium`, or `low`, and
  `unusable` a boolean. Invalid or missing items are run again with a fresh instance and the same prompt (only those
  items).
- Prompt: `LABELING_PROMPT` in `scripts/label_checks/llm_prompts.py`. The placeholder `{label_block}` holds one line
  per label in the fixed label order, `<label>: <official definition>`; the line of politics reads
  `politics: (official IPTC name "politics and government") <definition>` (`label_block()` in the same file).
- Released as `llm_label`, `llm_second_label`, `llm_confidence`, and `llm_unusable` in `audit_items.csv`.

## 5. Comparison

- Agree: the LLM label (`primary`) equals the editorial label and the LLM did not mark the item unusable
  (`llm_label_matches_editorial`).
- Disagree: every other item, including every item that the LLM marked unusable.
- Lenient agreement (reported only): the editorial label is the primary or the secondary LLM label
  (`editorial_label_in_llm_labels`).

## 6. Blind adjudication

- Every disagree item goes to a fresh blind adjudicator instance, in batches with the limits of Section 4. The
  candidates are the editorial label and the LLM label, shown as option_1 and option_2 in an order drawn with
  `numpy.random.default_rng(20261119)` (one fair coin per item, items in item order). When the two candidates are
  identical (an unusable item whose LLM label equals the editorial label), the item is shown with option_1 only.
- The origin of each option is kept apart from the adjudicator input. Validation and re-runs follow Section 4.
- Prompt: `ADJUDICATION_PROMPT` in `scripts/label_checks/llm_prompts.py`.
- Outcome per item: the editorial label is chosen, the LLM label is chosen, both are acceptable, neither fits (with
  the correct label), or unusable. Released in `llm_adjudication.csv`, with the origin of both options.

## 7. Spot check of the agreed items (Annotator B)

- 60 agreed items are drawn with `numpy.random.default_rng(20261120)`, allocated to the sources in proportion to
  their number of agreed items (largest-remainder rounding), with at least 5 per source where a source has at least
  5 agreed items (taken from the largest stratum to keep 60 in total).
- Annotator B is a fresh blind LLM instance with the prompt and batching of Annotator A and without candidate
  labels. Annotators A and B and the adjudicator are the same LLM, so their agreement is not independent agreement.
- B confirms an item when its primary or secondary label equals the agreed label. Released in
  `spot_check_llm_labels.csv`.

## 8. Decisions by the authors

Only these items go to the authors:

1. disagree items whose adjudication confidence is not high, or whose decision is neither or unusable;
2. spot-check items that B does not confirm.

For decided items whose language is not English or Indonesian, a fresh blind translator instance translates the
headline and the first 200 words (the first 1,000 characters for ja, zh, th, my, km, and lo) into English. Prompt:
`TRANSLATION_PROMPT` in `scripts/label_checks/llm_prompts.py`. For English and Indonesian items the original
headline and the first 200 words are shown.

The decision sheet holds per item the task, the language, the English headline and text, the options, the
decision, an optional second label, and a note:

- Task `choose_between` (decided adjudication items with two distinct candidates): option A and option B are the
  editorial label and the LLM label, in an order drawn with `numpy.random.default_rng(20261121)` that is independent
  of the adjudicator order. Allowed decisions: A, B, both, neither (with the correct label), or unusable.
- Task `label_from_scratch` (decided spot-check items, and decided adjudication items with a single candidate): no
  options. The decision is one of the 17 labels or unusable, and an optional second label is given when the article
  has two central topics.
- No LLM suggestion, confidence, rationale, or adjudicator choice is shown (but see Section 11).

The decisions are released in `author_decisions.csv`, with the options, their origin, and the resulting status.

## 9. Status of each item

- Agreed item, not spot-checked: correct (its error is covered by the spot-check error rate).
- Agreed item, spot-checked, confirmed by B: correct.
- Agreed item, spot-checked, not confirmed by B: decision of the authors. A decided label or second label equal to
  the agreed label gives correct, another label gives wrong, and unusable gives unusable.
- Disagree item, not decided by the authors: adjudication outcome (editorial label chosen gives correct, LLM label
  chosen gives wrong, both acceptable gives both_acceptable).
- Disagree item, decided by the authors: the decision is mapped in the same way (both gives both_acceptable,
  neither gives wrong, unusable gives unusable). For a `label_from_scratch` adjudication item, a decided label equal
  to the editorial label gives correct, a second label equal to it gives both_acceptable, and any other label gives
  wrong.
- An item without a decision is pending.

The status of this procedure is `status_prespecified` in `audit_items.csv`.

## 10. Metrics

1. Annotator A against the editorial label per source and overall: number of items, agreement (strict: primary
   label; lenient: primary or secondary label), and number of unusable items.
2. Adjudication outcomes, the confidence of the adjudicator, and the status after the decisions of the authors.
3. Spot check: confirmation rate of B with a Clopper-Pearson 95% interval, and the error rate after the decisions
   of the authors (pending items excluded) with a Clopper-Pearson 95% interval.
4. Share of correct editorial labels per source s:

   acc_s = P_s(agree) (1 - e) + P_s(disagree) P_s(editorial label correct | disagree)

   where e is the spot-check error rate after the decisions of the authors (pooled over sources because the spot
   check is small), P_s(agree) is taken over all audited items of s, and P_s(editorial label correct | disagree)
   over the resolved, usable disagree items of s. The strict share counts correct; the lenient share counts correct
   and both_acceptable. The population estimate is the sum over sources of (N_s / 8,650) acc_s. The 95% interval
   comes from a stratified bootstrap with 2,000 resamples of the items within each source (seed 20261122), with e
   recomputed from the spot-checked items of each resample. Unusable and pending items are reported separately.
5. Descriptive model check on the 300 items with the test predictions of seven models (arg-max of the scores): the
   teacher, StaticKD, the Model2Vec classifier, MiniLM-L6 (the run with temperature 1 that the paper reports),
   DistilmBERT, TF-IDF + SVM, and subword fastText, all trained with KD. Accuracy against the editorial label and
   against the verified label: agreed items keep the editorial label, adjudicated items take the winning label,
   both_acceptable items accept either label, neither items take the label given by the authors or the adjudicator,
   and unusable and pending items are excluded.

## 11. Deviations and additions

**Number of decided items.** The authors decided 44 items instead of the expected 40 or so. The adjudicator gave
medium or low confidence on 43 of the 68 disagree items and returned no neither or unusable decision, and B did not
confirm 1 spot-check item. The routing rule was not changed.

**Translation batches** used a limit of 40,000 characters; Section 8 named no limit.

**Blindness check.** The file access of every LLM instance was logged; each instance read only its own batch file.

**Provisional estimate.** Section 10 was extended by a provisional estimate that uses the LLM verdict (the
adjudicator decision, or the label of B for an unconfirmed spot-check item, counted as an error) in place of a
pending decision of the authors. It is reported next to the estimate of Section 10, never instead of it. No
decision remained pending, so both estimates are equal.

**Pooled fallback.** When a source has no resolved usable disagree item, P_s(editorial label correct | disagree)
takes the pooled value over the sources. Every source had resolved disagree items, so the fallback was not used.

**Model check.** The model check also reports the accuracy against the editorial label on the subset of items that
have a verified label, so that both accuracies cover the same items.

**Decisions of the authors.** The authors did not fill the decision sheet blind. They decided all 44 items in an
interview held by an LLM session. For each item the session showed a one-sentence summary of the article, the two
candidate labels without their origin, and its own recommended answer with a short reason; the session had not
opened the key of the options or the answer key. The authors accepted the recommendation for 43 items and chose
differently for 1 (A008). The decisions are therefore a review of LLM suggestions by the authors and are reported
as such, not as independent blind human annotation. No second human annotator took part in the audit, MasakhaNEWS
was not audited, and the lenient definition was kept as specified.

**Post-hoc recheck.** After all decisions were final, the 62 items with the status wrong (55) or both_acceptable
(7) were reread by a separate LLM session with the origin of each label visible. The recheck found no mapping error:
every section or category name maps to the IPTC topic that it names, and the mapping table reproduces the label of
all 8,650 articles of the audit population. It found 42 true mismatches between the section and the main topic of
the article, 16 items whose editorial label is a main or co-main topic, 3 audit label errors that follow systematic
LLM tendencies (celebrity stories labeled as arts instead of human interest, and fashion labeled as lifestyle
instead of arts), and 1 unclear item. The authors decided the three items that the recheck flagged for a decision:
A027 both_acceptable, A032 correct, and A222 both_acceptable. The recheck and these decisions changed the status of
13 items (`posthoc_recheck.csv`; the result is `status_final` in `audit_items.csv`).

The share of correct editorial labels is 79.3% strict [74.4–83.9%] and 81.9% lenient [77.1–86.3%] under the
pre-specified procedure, and 80.4% strict [75.7–84.8%] and 86.5% lenient [82.6–90.4%] after the recheck. Both sets
of numbers are reported, and the second is marked as post-hoc.

**Verification of all final labels.** The authors verified the final label of all 300 audited articles from the
title and an English translation of the opening text and found every final status correct; no item changed
(`final_label_verified_by_authors` in `audit_items.csv`).

**Agreement statistic.** Cohen's kappa between Annotator A and the editorial label is 0.75 (232 of 300 items agree;
an item that Annotator A marked unusable counts as a disagreement).
