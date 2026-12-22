# StaticKD: a multilingual IPTC news topic classifier for CPU inference

StaticKD classifies news articles in many languages into the 17 top-level topics of the IPTC Media Topic
taxonomy. The model is a table with 17 topic scores per token piece. Classifying an article means tokenizing
it, averaging the table rows of its tokens, and adding a bias. This needs only NumPy and `tokenizers`.

The model is made in two stages:

- **Stage 1** distills the open multilingual IPTC classifier of Kuzman and Ljubešić
  ([`classla/multilingual-IPTC-news-topic-classifier`](https://huggingface.co/classla/multilingual-IPTC-news-topic-classifier),
  XLM-RoBERTa-large) into a linear classifier on aligned multilingual token embeddings
  ([`minishlab/potion-multilingual-128M`](https://huggingface.co/minishlab/potion-multilingual-128M)). The
  classifier is then folded into the embeddings, which gives a token-logit table with 500,353 pieces. The
  tables of three training runs are averaged.
- **Stage 2** folds the vocabulary of this table. It removes the pieces that shorter pieces replace with little
  error and adds the remaining error to the pieces that stay. The result has 335,441 pieces. Stage 2 needs
  no text, no training, and no GPU, and it takes less than one minute on a laptop CPU.

On a new test set of 12,744 articles in 47 languages, StaticKD reaches a macro-F1 of 0.543. This is 90.7% of
the score of the teacher (0.598). StaticKD classifies 460 articles per second on one laptop CPU core, which is
683 times the speed of the 8-bit teacher on the same articles. The model file takes 23 MiB, and the loaded
model takes 342 MiB of memory. Stage 1 alone takes 501 MiB.

This repository contains the code of the paper *StaticKD: Distilling a Multilingual IPTC News Topic Classifier
into a Two-Stage Folded Token-Logit Table for CPU Inference*: data collection, test-set construction, teacher
labeling, both stages of StaticKD, all baselines, the statistical tests, the CPU benchmark, the label checks,
and a notebook that explains the study and computes its results. The data and the models are released
separately (see [Data and models](#data-and-models)).

## Installation

Python 3.10 or newer is needed (the paper used Python 3.12.4).

```bash
git clone https://github.com/obikastanya/statickd-iptc.git
cd statickd-iptc
python -m venv env
source env/bin/activate                  # Windows: env\Scripts\activate
pip install -r requirements.txt          # inference only
pip install -r requirements-research.txt # the full study (see docs/reproduce.md for PyTorch)
pip install -e .                         # optional: install the statickd package
```

## Quick start

Download the data record into `data/zenodo/` (see [Data and models](#data-and-models)). It contains StaticKD in
`data/zenodo/models/statickd/`. The standalone example needs only `numpy` and `tokenizers`:

```bash
python examples/predict.py "The central bank raised its benchmark interest rate to curb inflation."
```

The same model through the package:

```python
from statickd import StaticKDModel

model = StaticKDModel.load("data/zenodo/models/statickd")
model.predict_labels(["Bank Indonesia menaikkan suku bunga acuan untuk menahan inflasi."])
# ['economy, business and finance']
```

The input should be the title and body of an article. The first 512 words are enough.

## Building StaticKD

Stage 2 starts from the Stage 1 table, which is part of the data record. This command builds StaticKD on the CPU
and checks that the result equals the released model:

```bash
python scripts/fold_vocabulary.py --compare data/zenodo/models/statickd
```

The option `--pieces` sets another vocabulary size, for example `--pieces 250000`. The Stage 1 table itself can be
trained again on a GPU from the teacher logits of the data record:

```bash
python scripts/train_statickd.py --codes full --seeds 0 1 2   # three runs and their average
python scripts/fold_vocabulary.py                             # Stage 2
```

## Repository layout

| Path | Content |
|---|---|
| `src/statickd/student.py` | Stage 1: training, folding of the classifier into a token-logit table, averaging of the runs; NumPy inference |
| `src/statickd/vocab_folding.py` | Stage 2: backoff segmentation, backoff error, selection within scripts, absorption; frequency pruning as the comparison method |
| `src/statickd/teacher.py` | the XLM-R-large teacher and its logits |
| `src/statickd/experiments.py` | the registry of all Stage 1 runs (training variants and seeds) |
| `src/statickd/baselines.py`, `transformer_student.py`, `sdstyle.py` | fastText, TF-IDF + SVM, Model2Vec, MiniLM-L6, DistilmBERT, the SD-style baseline, and the teacher on the CPU |
| `src/statickd/corpus/` | the CC-News 2019–2021 distillation articles and the held-out set |
| `src/statickd/testset/` | test-set construction: CC-NEWS download, extraction, mapping of section names to IPTC topics, public datasets, filters, sampling |
| `src/statickd/data.py`, `annotations.py` | loaders for the articles and for the labels of the label checks |
| `src/statickd/evaluation.py`, `analysis.py`, `comparisons.py` | metrics, site-cluster bootstrap, paired tests, Holm correction, TOST, calibration |
| `src/statickd/benchmark.py` | speed and memory on the CPU |
| `src/statickd/viz.py` | style of the figures |
| `src/statickd/config.py`, `paths.py`, `runs.py` | the 17 labels and the preprocessing, all file locations, all run names |
| `scripts/` | commands for teacher labeling, both stages, baselines, evaluation, the CPU benchmark, and the test set |
| `scripts/analyses/` | the results of the paper, one script per group of tables |
| `scripts/figures/` | the figures of the paper |
| `scripts/label_checks/` | article-level audit, blind double annotation, and mapping audit from the released labels; the LLM prompts |
| `scripts/extra_training/` | training of the SD-style baseline, the linear Model2Vec classifier, the 20,000-article control, and the reduced-precision baselines |
| `notebooks/StaticKD_IPTC.ipynb` | the study step by step with its results |
| `examples/predict.py` | standalone inference |
| `docs/reproduce.md` | every step of the study with its command |
| `docs/label_audit_protocol.md` | the protocol of the article-level audit |
| `results/measurements/` | CPU measurements, tuning grids, and training logs of the paper |
| `data/README.md` | the data record and how the code uses it |

## Data and models

The data and the models are not stored in this repository:

| What | Where |
|---|---|
| data record: test set with texts, labels of the label checks, distillation data with teacher logits, predictions of every run, StaticKD, and its Stage 1 table | <https://doi.org/10.5281/zenodo.24646310> |
| StaticKD with a standalone inference script | <https://huggingface.co/obikastanya/statickd-iptc> |
| EMMediaTopic 1.0 (only needed to collect the distillation data again) | CLARIN.SI, <http://hdl.handle.net/11356/1991> |

Unpack the data record into `data/zenodo/` or set the environment variable `STATICKD_DATA` to its folder.
`data/README.md` explains how the code uses it. Steps that are run again write their outputs below the
repository folder or below the folder in `STATICKD_ROOT`.

## Reproducing the paper

The notebook `notebooks/StaticKD_IPTC.ipynb` explains the method and computes the results of the paper from the data
record and the measurements in `results/measurements/`. It builds StaticKD from the Stage 1 table and needs no GPU.
Its `RUN_*` switches repeat the heavy steps from the beginning instead. The same results can be computed without the
notebook by the scripts in `scripts/analyses/`, for example:

```bash
python scripts/analyses/stage2_variants.py     # vocabulary folding against Stage 1 and frequency pruning
python scripts/analyses/model_comparison.py    # StaticKD against the teacher and all baselines
```

[`docs/reproduce.md`](docs/reproduce.md) lists every command, the table or figure that it produces, and the few
results that need files outside the data record.

## Rebuilding the test set

The test set has 12,744 news articles in 47 languages with labels from human annotators or from the
sections and categories under which newsrooms published the articles. Its labels never come from the
teacher. The articles come from 2024–2026 pages of the Common Crawl news crawl (CC-NEWS) and from five
public datasets (MasakhaNEWS, MN-DS, L3Cube-IndicNews, a Bangla news dataset, and IndoNews).

The data record holds the texts. As an alternative, the reconstruction script fetches the same articles again from
their original sources, extracts their texts with the same code, and checks every text against its released hash:

```bash
python -m statickd.testset.external             # public datasets
python scripts/rebuild_testset.py --download    # the 32 CC-NEWS WARC files (about 34 GB)
python scripts/rebuild_testset.py --workers 8   # rebuild data/processed/testset_jsonld/unified_test.jsonl and verify it
```

`docs/reproduce.md` describes the full construction, which samples the test set from all candidate articles.

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). StaticKD is released
under CC BY-SA 4.0. The terms of the data record are given on its Zenodo page.

## Citation

Please cite the paper (see [`CITATION.cff`](CITATION.cff)):

```
<citation, added on publication>
```
