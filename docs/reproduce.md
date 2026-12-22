# Reproducing the study

All commands run from the repository root. The scripts add `src/` to the Python path themselves. For
`python -m statickd...` commands, set `PYTHONPATH=src` first (Windows PowerShell: `$env:PYTHONPATH="src"`).
All file locations are defined in `src/statickd/paths.py`.

There are two ways to reproduce the results:

- **From the data record (no GPU).** Download the data record into `data/zenodo/` (or set `STATICKD_DATA`, see
  `data/README.md`). Then either run the notebook `notebooks/StaticKD_IPTC.ipynb` with every `RUN_*` switch set to
  `False`, or run the scripts of Steps 5, 9, 10, and 11. Both read the articles, the teacher logits, the predictions
  of every run, the annotations, and the models from the record. The CPU measurements and the training logs come
  from `results/measurements/`. The notebook also downloads the potion embeddings and the tokenizers of the
  transformers from Hugging Face.
- **From the beginning.** Run every step below. Each step writes to `data/`, `models/`, or `results/` (below the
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

## 1. Distillation articles (about 1 h)

```bash
python -m statickd.corpus.ccnews --per-lang 3000 --heldout 300
python -m statickd.corpus.expand --extra 5000
```

These commands stream the 2019–2021 files of `CloverSearch/cc-news-mutlilingual` for each language, filter the
articles, and split distillation and held-out data by news site. The first command takes up to 3,000 articles per
language and at most 150 per site. The second adds up to 5,000 per language and raises the limit to 400 per site.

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
python -m statickd.testset.external             # the public datasets -> data/raw/testset_external/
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
4. `external` downloads the public datasets. Besides the five datasets of the test set, it loads an Amharic and a
   Swahili news dataset as further candidates. The sampling prefers human labels and draws none of their articles.
5. `unified` merges all sources, removes near-duplicates and articles that overlap the training data, and
   samples the final set into `data/processed/testset_jsonld/unified_test.jsonl`.
6. `verify_testset.py` compares the result with the manifest by text hash and label.

Web pages and public datasets can change, so a set that is sampled again can differ slightly from the test set of the
paper. The manifest identifies the exact 12,744 articles.

## 4. Stage 1 of StaticKD (about 5 minutes per run on the GPU)

```bash
python scripts/train_statickd.py --codes full --seeds 0 1 2    # the three runs of StaticKD and their average
python scripts/train_statickd.py                               # all runs of src/statickd/experiments.py (about 6 h)
python scripts/extra_training/ccnews_only_20k.py               # control with 20,000 CC-News articles
```

Every run distills the teacher into a linear classifier and folds the classifier into a token-logit table
(`models/students/`). The tables of the seeds 0, 1, and 2 are averaged into the Stage 1 table with 500,353 pieces
(`models/final/stage1/`). Runs that already have a model and predictions are skipped. Two workers can share a 6-GB
GPU (`--worker 0 --num-workers 2` and `--worker 1 --num-workers 2`).

## 5. Stage 2 of StaticKD (less than one minute on the CPU)

```bash
python scripts/fold_vocabulary.py                                          # models/final/statickd/
python scripts/fold_vocabulary.py --compare data/zenodo/models/statickd    # also compare with the released model
```

Stage 2 reads only the Stage 1 table and its tokenizer. If Step 4 was not run, it takes the Stage 1 table of the data
record. The result has 335,441 pieces.

The tables of the experiments on vocabulary folding are built by another script. Nothing is trained here:

```bash
python scripts/build_stage2_variants.py                                    # Table 4, Fig. 3 (about 20 minutes)
python scripts/build_stage2_variants.py --groups frozen other_tables seed_ensembles   # Table 4, Table 6, Section 6.7
```

The first command needs only the data record. The second needs the trained runs of Step 4 and, for the last row of
Table 6, the linear Model2Vec classifier of Step 6. The option `--check` compares the predicted topics of the test
set with the predictions of the record.

## 6. Baselines (about 4 h, plus many hours for the grid)

```bash
python scripts/tune_baselines.py                       # fastText and TF-IDF grid on the development set
python scripts/train_baselines.py                      # fastText + KD, TF-IDF + SVM + KD, fastText on GPT-4o labels
python scripts/train_model2vec.py                      # Model2Vec classifier
python scripts/extra_training/model2vec_linear.py      # linear Model2Vec classifier, seed 0
python scripts/extra_training/model2vec_linear_seeds.py --seed 1
python scripts/extra_training/model2vec_linear_seeds.py --seed 2
python scripts/extra_training/model2vec_linear_seeds.py --ensemble
python scripts/train_transformers.py --only minilm_kd_t1 minilm_kd_t2 distilmbert_kd
python scripts/train_transformers.py --max-length 512 --only minilm_kd_t1_len512 distilmbert_kd_len512
python scripts/extra_training/sdstyle_tune.py --size small --lr 1e-3 1e-2 --hidden 256 1024    # also --size large
python scripts/extra_training/sdstyle_tune.py --select                                         # settings chosen on the development set
python scripts/extra_training/sdstyle_train_final.py --size small --seeds 0 1 2                # also --size large
python scripts/extra_training/reduced_precision_baselines.py                                   # 16-bit and 8-bit versions
```

The SD-style models with 0.13 and 0.27 billion parameters are the sizes `small` and `large`.

## 7. Teacher predictions

```bash
python scripts/evaluate_model.py --name teacher --spec teacher-gpu --sets dev heldout test
python scripts/evaluate_model.py --name teacher_onnx_int8 --spec teacher-onnx-int8 --sets dev test --threads 8 --batch-size 8
python scripts/validity_silver.py                      # English CC-NEWS articles with newsroom sections (Section 6.1)
```

## 8. CPU benchmark

Run it on an idle machine. Every session type is repeated three times, and the memory of the smaller vocabularies is
measured once:

```bash
python scripts/run_benchmarks.py --session main --repetition 1                 # then 2 and 3
python scripts/run_benchmarks.py --session additional --repetition 1           # then 2 and 3
python scripts/run_benchmarks.py --session reduced_precision --repetition 1    # then 2 and 3
python scripts/run_benchmarks.py --session sd_style --repetition 1             # then 2 and 3
python scripts/run_benchmarks.py --session size_curve
python scripts/cpu_topology_windows.py                                         # Windows only: core types of the machine
```

New measurements go to `results/final/`. The measurements of the paper are in `results/measurements/`.

## 9. Results of the paper

Each script reads the predictions of the data record (or of the steps above) and writes a JSON file and its tables to
`results/analyses/`. They can run in any order.

| Command | Result |
|---|---|
| `python scripts/analyses/stage2_details.py` | counts and backoff errors of Stage 2, comparison with the released model (Sections 3.4 and 6.2) |
| `python scripts/analyses/stage2_variants.py` | parts of Stage 2 and frequency pruning (Tables 4 and S8) |
| `python scripts/analyses/seed_ensembles.py` | the 120 ensembles of three seeds (Section 6.7) |
| `python scripts/analyses/vocabulary_sizes.py` | seven vocabulary sizes and language coverage (Tables 5 and S5) |
| `python scripts/analyses/other_tables.py` | vocabulary folding on ten other tables (Tables 6 and S6) |
| `python scripts/analyses/model_comparison.py` | accuracy and paired tests of all models (Tables 7 and S8) |
| `python scripts/analyses/label_noise.py` | accuracy on checked labels (Table S4) |
| `python scripts/analyses/robustness_checks.py` | sources, sites, and topics of the test set (Sections 6.1 and 6.7, Table S12) |
| `python scripts/analyses/stage1_training.py` | components of the training (Tables 8, S7, and S8) |
| `python scripts/analyses/training_recipe_differences.py` | Stage 1 and the linear Model2Vec classifier side by side (Table S2) |
| `python scripts/analyses/subgroups_and_languages.py` | subgroups, sources, languages, and topics (Tables S9, S10, and S11, Section S4.3) |
| `python scripts/analyses/token_analysis.py` | tokens behind the predictions (Table S14) |
| `python scripts/analyses/cpu_benchmark_summary.py` | speed, memory, and file size (Table 9) |
| `python scripts/analyses/calibration_and_cascade.py` | calibration and the cascade with the teacher (Tables 10 and S13) |

Most scripts take less than one minute. `subgroups_and_languages.py` and `token_analysis.py` first count the tokens of
the distillation data, which takes several minutes.

## 10. Figures

```bash
python scripts/figures/draw_figures.py
cd scripts/figures && pdflatex fig_pipeline.tex && pdflatex fig_folding.tex
```

`draw_figures.py` reads the results of `model_comparison.py`, `stage1_training.py`, `vocabulary_sizes.py`, and
`cpu_benchmark_summary.py` and writes the figures to `results/final/figures/`. The two diagrams of the method are
TikZ files.

## 11. Label checks

The label checks start from the CSV files in `annotations/` of the data record:

```bash
python scripts/label_checks/article_audit.py             # article-level audit of 300 editorial labels
python scripts/label_checks/blind_double_annotation.py   # double annotation of 100 articles, mapping audit
python scripts/label_checks/draw_samples.py              # draws both samples again and compares them with the record
```

`docs/label_audit_protocol.md` is the protocol of the article-level audit. `scripts/label_checks/llm_prompts.py` holds the
three prompts of the LLM. The workbooks of the two annotators and of their joint decisions are in
`annotations/workbooks/` of the data record, and the CSV files hold the same labels.

## Results that need more than the data record

- Training, tuning, quantization, and the variants of Steps 4 to 6 need a GPU or many CPU hours. The record holds the
  predictions of all reported runs.
- `build_stage2_variants.py --groups frozen other_tables seed_ensembles` needs the trained runs of Step 4, because the
  record holds only the averaged Stage 1 table.
- The CPU benchmark gives the same values only on the same machine.
- The full construction of the test set in Step 3 needs the original web archives and datasets.
