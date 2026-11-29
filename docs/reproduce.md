# Reproducing the study

All commands run from the repository root. The scripts add `src/` to the Python path themselves. For
`python -m statickd...` commands, set `PYTHONPATH=src` first (Windows PowerShell: `$env:PYTHONPATH="src"`).
All file locations are defined in `src/statickd/paths.py`.

There are two ways to reproduce the results:

- **From the data record (no GPU, minutes to hours).** Download the data record into `data/zenodo/` (or set
  `STATICKD_DATA`, see `data/README.md`). Run the notebook `notebooks/StaticKD_IPTC.ipynb` with every `RUN_*`
  switch set to `False`, then the scripts of Steps 9 and 10. They read the test set with its texts, the
  distillation data, the predictions of every run, the annotations, and the released models from the record, and
  the CPU benchmarks and training logs from `results/measurements/`. The notebook also downloads the teacher
  (about 2 GB), the potion embeddings, and the tokenizers of the transformer baselines from Hugging Face.
- **From scratch.** Run every step below. Each step writes to `data/`, `models/`, or `results/` (below the
  repository folder or `STATICKD_ROOT`), and these outputs are used instead of the released files. The heavy
  steps also have a `RUN_*` switch in the notebook.

The run times are for the machine of the paper: Intel Core Ultra 7 155H (22 logical CPUs), NVIDIA RTX 4050 Laptop
GPU with 6 GB, Windows 11, Python 3.12.4.

## 0. Setup

```bash
python -m venv env
source env/bin/activate                     # Windows: env\Scripts\activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124   # or /whl/cpu
pip install -r requirements-research.txt
```

Two files are downloaded by hand:

- EMMediaTopic 1.0 from CLARIN.SI (<http://hdl.handle.net/11356/1991>) → `data/raw/EMMediaTopic-1.0.jsonl`;
- fastText `lid.176.bin` (<https://fasttext.cc/docs/en/language-identification.html>) → `models/lid/lid.176.bin`.

The teacher, the potion embeddings, and the pretrained transformer checkpoints are downloaded from
Hugging Face on first use into `models/hf_cache/`.

## 1. Distillation corpus (about 1 h)

```bash
python -m statickd.corpus.ccnews --per-lang 3000 --heldout 300
python -m statickd.corpus.expand --extra 5000
```

These commands stream the 2019–2021 per-language files of `CloverSearch/cc-news-mutlilingual`, filter
them, and split training and held-out data by news site.

## 2. Teacher labels (about 1.6 GPU hours)

```bash
python scripts/label_with_teacher.py --corpora emmediatopic ccnews_train ccnews_heldout ccnews_train_extra
python scripts/label_with_teacher.py --time-sample 5000      # labeling speed reported in the paper
```

The first command writes `data/processed/teacher_labels/*.parquet`. The released teacher logits can
replace this step (see `data/README.md`).

## 3. Test set

The data record holds the 12,744 test articles with their texts (`testset_manifest/test_manifest.csv`), and the
code reads them from there. To rebuild the texts from the original sources instead, `scripts/rebuild_testset.py`
fetches exactly the articles of the manifest again and rebuilds their texts with the extraction code of the
construction pipeline. It writes them in the manifest's order, which is the row order of the released
predictions, and checks the text hash and the label of every article. The rebuilt file
`data/processed/testset_jsonld/unified_test.jsonl` is read only when the manifest is not present.

```bash
python -m statickd.testset.external             # the five public datasets -> data/raw/testset_external/
python scripts/rebuild_testset.py --download    # the 32 CC-NEWS WARC files (about 34 GB)
python scripts/rebuild_testset.py --workers 8   # rebuild and verify (a few minutes with 8 workers)
```

**Full construction pipeline (about 6 h).** These commands build the candidate pools from all
downloaded articles and sample the test set again:

```bash
python -m statickd.testset.ccnews_warc --start 2024-01 --end 2026-08 --files-per-month 1
python -m statickd.testset.jsonld --workers 10
python -m statickd.testset.silver --per-cell 50 --per-domain 5 --min-lang-docs 100
python -m statickd.testset.external
python -m statickd.testset.unified --per-cell 50 --min-lang-docs 30
python scripts/verify_testset.py
```

1. `ccnews_warc` downloads one CC-NEWS WARC file per month.
2. `jsonld` extracts the news articles and their schema.org section names.
3. `silver` maps the section names to IPTC topics and filters the articles.
4. `external` downloads the five public datasets.
5. `unified` merges all sources, removes near-duplicates and articles that overlap the training data, and
   samples the final set into `data/processed/testset_jsonld/unified_test.jsonl`.
6. `verify_testset.py` compares the result with the manifest by text hash and label.

The study also removed test candidates that overlapped an early development sample of 320 articles. This
sample is not released, so a candidate pool built again can keep a few articles that the original run
removed. The manifest identifies the exact 12,744 articles that were used.

## 4. StaticKD (all runs of the registry, about 3 GPU hours)

```bash
python scripts/train_statickd.py                       # all runs of src/statickd/experiments.py
python scripts/train_statickd.py --codes full tau2     # a subset
```

Two trainings can share a 6-GB GPU (`--worker 0 --num-workers 2` and `--worker 1 --num-workers 2`). The
final model (the table average of seeds 0, 1, and 2) and the compact variant are built in Section 6.2 of
the notebook.

## 5. Baselines (about 4 h, plus many hours for the grid)

```bash
python scripts/tune_baselines.py                       # fastText and TF-IDF grid on the development set
python scripts/train_baselines.py                      # fastText + KD, TF-IDF + SVM + KD, fastText on GPT-4o labels
python scripts/train_model2vec.py
python scripts/train_transformers.py --only minilm_kd_t1 minilm_kd_t2 distilmbert_kd
python scripts/train_transformers.py --max-length 512 --only minilm_kd_t1_len512 distilmbert_kd_len512
```

## 6. Teacher predictions

```bash
python scripts/evaluate_model.py --name teacher --spec teacher-gpu --sets dev heldout test
python scripts/evaluate_model.py --name teacher_onnx_int8 --spec teacher-onnx-int8 --sets dev test --threads 8 --batch-size 8
python scripts/validity_silver.py                      # same-language check of the editorial labels
```

## 7. CPU benchmark

Run on an otherwise idle machine, three times in separate sessions:

```bash
python scripts/run_benchmarks.py --run 1               # then --run 2 and --run 3
```

## 8. Numbers, tables, and figures

Run the notebook. With every `RUN_*` switch set to `False`, it reads the data record (or the outputs of the steps
above) and writes `results/final/paper_numbers.json`, `results/final/paper_generated/*.tex`, and
`results/final/figures/`. Some scripts of Step 9 read `results/final/paper_numbers.json`, so run the notebook
first.

## 9. Additional analyses

The scripts in `scripts/analyses/` produce the additional results of the paper and the final versions of
two figures. They need the outputs of the steps above. Each script describes its output in its docstring;
all outputs go to `results/analyses/`. Run them in this order, because later scripts read earlier outputs.

**Sparse-Distillation-style baseline**

```bash
python scripts/analyses/sdstyle_tune.py --size small --lr 1e-3 1e-2 --hidden 256 1024   # also --size large
python scripts/analyses/sdstyle_tune.py --select
python scripts/analyses/sdstyle_train_final.py --size small --seeds 0 1 2                # also --size large
python scripts/analyses/sdstyle_analysis.py
python scripts/analyses/sdstyle_benchmark.py --run 1                                     # then --run 2 and --run 3
python scripts/analyses/sdstyle_benchmark_summary.py
```

**Cascade with the teacher**

```bash
python scripts/analyses/cascade_select_threshold.py      # threshold chosen on the development set
python scripts/analyses/cascade_test_accuracy.py
python scripts/analyses/cascade_benchmark.py --session 1 # then --session 2 and --session 3
python scripts/analyses/cascade_benchmark_summary.py
```

**fp16 storage and retention ratio**

```bash
python scripts/analyses/fp16_prediction_check.py
python scripts/analyses/fp16_rounding_bound.py
python scripts/analyses/retention_ratio_ci.py
```

**Robustness of the model comparison** (uses the annotations of the data record)

```bash
python scripts/analyses/data_and_testset_checks.py
python scripts/analyses/label_inventory_and_frozen_ensemble.py
python scripts/analyses/stratified_bootstrap_and_label_checks.py
python scripts/analyses/bbc_site_overlap_check.py
python scripts/analyses/ece_on_cleaner_labels.py
```

**Further baselines and reduced precision**

```bash
python scripts/analyses/model2vec_linear_head.py
python scripts/analyses/model2vec_linear_head_seeds.py --seed 1
python scripts/analyses/model2vec_linear_head_seeds.py --seed 2
python scripts/analyses/model2vec_linear_head_seeds.py --ensemble
python scripts/analyses/ccnews20k_data_ablation.py
python scripts/analyses/reduced_precision_variants.py
python scripts/analyses/minilm_int8_diagnostic.py
python scripts/analyses/reduced_precision_benchmark.py --runs 1 2 3
python scripts/analyses/variant_statistics.py
```

**Multiple-comparison correction and the forest plot**

```bash
python scripts/analyses/holm_families_and_bootstrap_checks.py
python scripts/analyses/convert_p_values.py
python scripts/analyses/holm_families_by_research_question.py
python scripts/analyses/restricted_inventory_18_comparisons.py
python scripts/analyses/fig_sig_forest.py
```

**Further CPU benchmarks and the trade-off figure**

```bash
python scripts/analyses/build_frozen_ensemble_model.py
python scripts/analyses/benchmark_frozen_ensemble_and_workloads.py
python scripts/analyses/benchmark_session_summary.py
python scripts/analyses/cpu_topology_windows.py         # Windows only: core types of the benchmark machine
python scripts/analyses/fig_tradeoff_memory.py
```

`fig_sig_forest.py` and `fig_tradeoff_memory.py` write the final versions of the significance forest plot
and the accuracy-throughput-RAM trade-off figure to `results/analyses/figures/`.

## 10. Label checks

The label checks start from the released annotations (`annotations/` of the data record):

```bash
python scripts/label_checks/article_audit.py             # article-level audit of 300 editorial labels
python scripts/label_checks/blind_double_annotation.py   # blind double annotation of 100 articles and the mapping audit
python scripts/label_checks/draw_samples.py              # draws both samples again and checks them
```

The protocol of the audit is in `docs/label_audit_protocol.md`, and the prompts of the LLM annotator are in
`scripts/label_checks/llm_prompts.py`. The annotation workbooks themselves are not released; their labels are in
the annotation files of the record.

## What needs files outside the data record

The notebook reproduces its numbers from the data record and the measurements alone. These additional
checks cannot be recomputed from them:

- the 22 exploratory runs of recipe selection, which are not released;
- the checks that need the trained student models or the archive of exploratory runs:
  `scripts/analyses/fp16_rounding_bound.py`, `scripts/analyses/build_frozen_ensemble_model.py`, and the search
  budget of `scripts/analyses/data_and_testset_checks.py`;
- the 8-gram overlap of every test article with the training data (`data_and_testset_checks.py`), which needs a
  test set built with the construction pipeline;
- the predictions of the unfolded linear-head Model2Vec pipelines and of the MiniLM-L6 int8 variants that the
  paper does not report (`scripts/analyses/variant_statistics.py` and `minilm_int8_diagnostic.py` print them
  when the models are trained again);
- every step that trains, quantizes, or benchmarks a model (these need the models of the study and, for the
  benchmarks, the same machine).

The raw public datasets (`python -m statickd.testset.external`) are needed for the MN-DS label-conflict check of
`scripts/analyses/holm_families_and_bootstrap_checks.py` and the category mapping check of
`data_and_testset_checks.py`.
