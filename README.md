# StaticKD: a multilingual IPTC news topic classifier for lightweight CPU inference

StaticKD classifies news articles into the 17 top-level topics of the IPTC Media Topic taxonomy in dozens
of languages. It is distilled from the open multilingual IPTC classifier of Kuzman and Ljubešić
([`classla/multilingual-IPTC-news-topic-classifier`](https://huggingface.co/classla/multilingual-IPTC-news-topic-classifier),
XLM-RoBERTa-large) into a student made of aligned multilingual static embeddings
([`minishlab/potion-multilingual-128M`](https://huggingface.co/minishlab/potion-multilingual-128M)) and a
linear head. After training, the head is folded into the embeddings, so the model is one table with 17
topic scores per token. Classifying an article means tokenizing it, averaging the table rows of its
tokens, and adding a bias. This needs only NumPy and `tokenizers`.

In the paper, StaticKD reaches a macro-F1 of 0.545 on a new test set of 12,744 articles in 47 languages,
91.1% of the teacher's score (0.598). The 34-MiB model classifies 539 articles per second on one laptop
CPU core.

This repository contains the code of the paper: data collection, test-set construction, teacher
labeling, training of StaticKD and all baselines, evaluation and statistics, CPU benchmarks, the label
checks, and a notebook that reproduces every number, table, and figure from the released data record. The
data and the trained models are released separately (see [Data and models](#data-and-models)).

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

Download the data record into `data/zenodo/` (see [Data and models](#data-and-models)); it contains the two
models in `data/zenodo/models/`. The standalone example needs only `numpy` and `tokenizers`:

```bash
python examples/predict.py "The central bank raised its benchmark interest rate to curb inflation."
python examples/predict.py --model data/zenodo/models/statickd_compact "Text of an article ..."
```

The same model through the package:

```python
from statickd import StaticKDModel

model = StaticKDModel.load("data/zenodo/models/statickd")
model.predict_labels(["Bank Indonesia menaikkan suku bunga acuan untuk menahan inflasi."])
# ['economy, business and finance']
```

The input should be the title and body of an article. The first 512 words are enough.

## Repository layout

| Path | Content |
|---|---|
| `src/statickd/config.py` | the 17 IPTC labels, preprocessing (title + body, first 512 words), model IDs |
| `src/statickd/paths.py` | locations of every data file the code reads or writes |
| `src/statickd/runs.py` | run names of the code and of the released predictions |
| `src/statickd/annotations.py` | loaders and estimators for the released label-check annotations |
| `src/statickd/data.py` | loaders: distillation data, development set, CC-News held-out set, test set |
| `src/statickd/corpus/` | multilingual CC-News 2019–2021 distillation corpus with a domain-disjoint held-out split |
| `src/statickd/teacher.py` | the XLM-R-large teacher and its soft labels |
| `src/statickd/student.py` | StaticKD: training, folding into a token table, ensembling, compact tokenizer, NumPy inference |
| `src/statickd/experiments.py` | the registry of all StaticKD runs (ablations, temperatures, seeds) |
| `src/statickd/baselines.py`, `transformer_student.py`, `sdstyle.py` | fastText, TF-IDF + SVM, Model2Vec, MiniLM-L6 and DistilmBERT students, the Sparse-Distillation-style baseline, the teacher on CPU |
| `src/statickd/testset/` | test-set construction: CC-NEWS WARC download, JSON-LD extraction, section-to-IPTC mapping, public datasets, filters, sampling |
| `src/statickd/evaluation.py`, `analysis.py` | metrics, site-cluster bootstrap, paired tests, Holm correction, TOST, calibration |
| `src/statickd/benchmark.py` | CPU-only latency, throughput, and RAM benchmark |
| `src/statickd/report.py`, `viz.py` | export of the paper's numbers and LaTeX tables, figure style |
| `scripts/` | command-line entry points for teacher labeling, training, evaluation, benchmarks, and the test set |
| `scripts/analyses/` | the additional analyses and robustness checks of the paper and the final versions of two figures |
| `scripts/label_checks/` | the article-level label audit, the blind double annotation, and the mapping audit, from the released annotations; the LLM prompts of the audit |
| `notebooks/StaticKD_IPTC.ipynb` | the study step by step; reproduces every number, table, and figure of the paper |
| `examples/predict.py` | standalone inference |
| `docs/reproduce.md` | every step of the study with its command and run time |
| `docs/label_audit_protocol.md` | the protocol of the article-level label audit |
| `results/measurements/` | CPU benchmarks, benchmark environment, tuning grids, and training logs of the paper |
| `data/README.md` | the released data files and where to place them |

## Data and models

The data and models are not stored in this repository:

| What | Where |
|---|---|
| data record: test set with texts, label-check annotations, distillation data with teacher logits, predictions of every run, StaticKD and StaticKD-compact | <https://doi.org/10.5281/zenodo.24646310> |
| StaticKD and StaticKD-compact with a standalone inference script | <https://huggingface.co/obikastanya/statickd-iptc>, <https://huggingface.co/obikastanya/statickd-iptc-compact> |
| EMMediaTopic 1.0 (only needed to rebuild the distillation data) | CLARIN.SI, <http://hdl.handle.net/11356/1991> |

Unpack the data record into `data/zenodo/` or set the environment variable `STATICKD_DATA` to its folder.
`data/README.md` explains how the code uses it. All paths are defined in `src/statickd/paths.py`; outputs of
steps that are run again go below the repository folder (or `STATICKD_ROOT`).

## Reproducing the paper

The notebook `notebooks/StaticKD_IPTC.ipynb` explains the method and reproduces the numbers, tables, and figures
of the paper from the data record and the measurements in `results/measurements/`. Its `RUN_*` switches recompute
each heavy step from scratch instead: the distillation corpus, the test set, the teacher labels, the training of
StaticKD and the baselines, the teacher predictions, and the CPU benchmark. The scripts in `scripts/analyses/`
produce the additional analyses of the paper and the final versions of two figures, and the scripts in
`scripts/label_checks/` the label checks. [`docs/reproduce.md`](docs/reproduce.md) gives every command in order and
lists the few results that need files outside the record.

## Rebuilding the test set

The test set has 12,744 news articles in 47 languages with labels from human annotators or from the
sections and categories under which newsrooms published the articles. Its labels never come from the
teacher. The articles come from 2024–2026 pages of the Common Crawl news crawl (CC-NEWS) and from five
public datasets (MasakhaNEWS, MN-DS, L3Cube-IndicNews, a Bangla news dataset, and IndoNews).

The data record releases the texts with the manifest. As an alternative, the reconstruction script fetches the
same articles again from their original sources, rebuilds their texts with the extraction code of the
construction pipeline, and checks every text against the hash in the manifest:

```bash
python -m statickd.testset.external             # public datasets
python scripts/rebuild_testset.py --download    # the 32 CC-NEWS WARC files (about 34 GB)
python scripts/rebuild_testset.py --workers 8   # rebuild data/processed/testset_jsonld/unified_test.jsonl and verify it
```

The full construction pipeline, which samples the test set from all candidate articles, is described in
`docs/reproduce.md`.

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). The StaticKD models are released
under CC BY-SA 4.0. The terms of the data record are given on its Zenodo page.

## Citation

Please cite the paper (see [`CITATION.cff`](CITATION.cff)):

```
<citation, added on publication>
```
