# Data

No data are stored in this repository. Everything the code needs is in the released data record and in the
two released models:

- data record: <https://doi.org/10.5281/zenodo.24646310>
- StaticKD and StaticKD-compact: <https://huggingface.co/obikastanya/statickd-iptc> and <https://huggingface.co/obikastanya/statickd-iptc-compact> (the same two models are also
  in the data record, folder `models/`)

Download the data record and unpack it into `data/zenodo/`, so that the folder looks like this:

```
data/zenodo/
  testset_manifest/      test set with texts and hashes, section-to-IPTC mapping, IPTC labels
  annotations/           article-level audit, blind double annotation, mapping audit
  distillation_logits/   distillation and development documents with texts and teacher logits
  predictions/           predictions of every run on the test, development, and held-out sets; runs.csv
  models/                statickd/, statickd_compact/
```

To keep the record elsewhere, set the environment variable `STATICKD_DATA` to its folder. All file locations are
defined in `src/statickd/paths.py`, and the record's own `README.md` describes every file and column.

## How the code uses the record

| Record folder | Read by |
|---|---|
| `testset_manifest/test_manifest.csv` | `statickd.data.load_unified_test()` (the test set with its texts), `scripts/verify_testset.py`, `scripts/rebuild_testset.py` |
| `testset_manifest/english_section_sample.csv` | `statickd.data.load_english_section_sample()` |
| `testset_manifest/selection_funnel.csv` | the notebook (construction funnel) |
| `distillation_logits/*.parquet` | `statickd.data` (training data, development set, held-out set) |
| `predictions/<set>/<run>.parquet` | `statickd.evaluation.load_logits()`; `statickd/runs.py` maps the run names of the code to the run names of the record |
| `annotations/` | `statickd.annotations`, `scripts/label_checks/`, the notebook, `scripts/analyses/` |
| `models/` | the notebook, `examples/predict.py`, the CPU benchmark |

When a step is run again (for example `scripts/label_with_teacher.py` or `scripts/train_statickd.py`), its output
in `data/processed/`, `models/`, or `results/` is used instead of the released file.

## Measurements shipped with the code

`results/measurements/` holds what cannot be measured again identically: the CPU benchmarks of every model, the
benchmark sessions of the additional analyses, the CPU topology and software environment of the benchmark machine,
the teacher's labeling speed, the baseline tuning grid, the tuning runs of the Sparse-Distillation-style baseline,
and the training logs of every trained run (`training_logs.json`, keyed by the run names of the record). The model
names inside the benchmark files are the run names of the code (see `src/statickd/runs.py`).

## Test set texts

The record releases the texts of the 12,744 test articles. `scripts/rebuild_testset.py` rebuilds them from the
original sources instead (the CC-NEWS WARC files listed in `testset_manifest/ccnews_warc_files.csv` and the five
public datasets) and checks every text against `text_sha1` (`sha1(" ".join(text.split()))`); see
`docs/reproduce.md`, Step 3.
