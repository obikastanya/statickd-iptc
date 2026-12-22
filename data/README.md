# Data

No data are stored in this repository. The code reads everything from the released data record:
<https://doi.org/10.5281/zenodo.24646310>. The record also contains StaticKD and its Stage 1 table. StaticKD is
published on Hugging Face as well: <https://huggingface.co/obikastanya/statickd-iptc>.

Download the data record and unpack its zip files into `data/zenodo/`, so that the folder looks like this:

```
data/zenodo/
  testset_manifest/      test set with texts and hashes, mapping of section names, IPTC labels
  annotations/           article-level audit, blind double annotation, mapping audit, annotator workbooks
  distillation_logits/   distillation, development, and held-out articles with texts and teacher logits
  predictions/           predictions of every run on the test, development, and held-out sets; runs.csv
  models/                statickd/ (335,441 pieces), stage1/ (500,353 pieces)
```

To keep the record elsewhere, set the environment variable `STATICKD_DATA` to its folder. All file locations are
defined in `src/statickd/paths.py`, and the `README.md` of the record describes every file and column.

## How the code uses the record

| Folder or file of the record | Read by |
|---|---|
| `testset_manifest/test_manifest.csv` | `statickd.data.load_unified_test()`, `scripts/verify_testset.py`, `scripts/rebuild_testset.py` |
| `testset_manifest/english_section_sample.csv` | `statickd.data.load_english_section_sample()` |
| `testset_manifest/selection_funnel.csv` | the notebook |
| `distillation_logits/*.parquet` | `statickd.data` (distillation data, development set, held-out set), frequency pruning in `scripts/build_stage2_variants.py` |
| `predictions/<set>/<run>.parquet` | `statickd.evaluation.load_logits()` |
| `predictions/seed_ensembles/` | `scripts/analyses/seed_ensembles.py` |
| `annotations/` (CSV files) | `statickd.annotations`, `scripts/label_checks/`, `scripts/analyses/label_noise.py`, `scripts/analyses/robustness_checks.py` |
| `models/stage1/` | `scripts/fold_vocabulary.py`, `scripts/build_stage2_variants.py`, `scripts/analyses/stage2_details.py` |
| `models/statickd/` | `examples/predict.py`, the notebook, the CPU benchmark |

The code reads the annotations only from the CSV files. The workbooks in `annotations/workbooks/` hold the same answers
in the form in which the annotators gave them.

When a step is run again (for example `scripts/label_with_teacher.py` or `scripts/train_statickd.py`), its output in
`data/processed/`, `models/`, or `results/` is used instead of the released file.

## Measurements shipped with the code

`results/measurements/` holds the values that no one can measure again identically. The names of the models and runs are
those of the data record (`predictions/runs.csv`).

| File | Content |
|---|---|
| `cpu_benchmark.jsonl`, `cpu_profile.jsonl` | speed and memory of every model, one row per process; share of the time spent in the tokenizer |
| `size_curve_memory.jsonl` | memory of the tables with 150,000 to 450,000 pieces |
| `cpu_topology.json`, `environment.json` | CPU cores and software versions of the benchmark machine |
| `teacher_labeling_time.json` | labeling speed of the teacher on the GPU |
| `baseline_grid.jsonl`, `baseline_grid_best.json` | development scores of the fastText and TF-IDF grids and the chosen settings |
| `sdstyle_tuning_runs.jsonl`, `sdstyle_tuning.json` | development scores of the SD-style grid and the chosen settings |
| `training_logs.json` | training history and time of every trained run |

## Texts of the test set

The record contains the texts of the 12,744 test articles. `scripts/rebuild_testset.py` rebuilds them from the original
sources instead: the CC-NEWS files listed in `testset_manifest/ccnews_warc_files.csv` and the five public datasets. It
checks every text against `text_sha1`, which is `sha1(" ".join(text.split()))` (see `docs/reproduce.md`, Step 3).
