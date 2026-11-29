"""Locations of every data file that the code reads or writes.

There are three kinds of files:

* the released data record (Zenodo): test-set manifest with texts, distillation data with teacher logits,
  predictions of every run, label-check annotations, and the two released models. It is read-only and lives in
  `data/zenodo/` (download it there) or wherever the environment variable `STATICKD_DATA` points;
* measurements that cannot be recomputed exactly (CPU benchmarks, training logs), shipped with this repository
  in `results/measurements/`;
* outputs that the code writes itself when a step is run again (`data/raw/`, `data/processed/`, `models/`,
  `results/`), below the project root `statickd.config.ROOT` (the repository folder, or `STATICKD_ROOT`).

When a step has been run again, its local output is used; otherwise the released file is read.
"""
import os
from pathlib import Path

from statickd.config import DATA_DIR, FINAL_DIR, MODELS_DIR, PREDICTIONS_DIR, PROCESSED_DIR, RAW_DIR, RESULTS_DIR

REPOSITORY_DIR = Path(__file__).resolve().parents[2]
PACKAGE_REFERENCE_DIR = Path(__file__).resolve().parent / "testset" / "iptc_reference"

# ----------------------------------------------------------------------------- released data record
ZENODO_DIR = Path(os.environ.get("STATICKD_DATA", DATA_DIR / "zenodo"))

TESTSET_RELEASE_DIR = ZENODO_DIR / "testset_manifest"
TEST_MANIFEST = TESTSET_RELEASE_DIR / "test_manifest.csv"                  # test articles with text and hash
ENGLISH_SECTION_SAMPLE = TESTSET_RELEASE_DIR / "english_section_sample.csv"
SECTION_MAPPING_RULES = TESTSET_RELEASE_DIR / "section_mapping_rules.csv"
PUBLIC_DATASET_CATEGORY_MAPPING = TESTSET_RELEASE_DIR / "public_dataset_category_mapping.csv"
CCNEWS_WARC_FILES = TESTSET_RELEASE_DIR / "ccnews_warc_files.csv"
SELECTION_FUNNEL = TESTSET_RELEASE_DIR / "selection_funnel.csv"
IPTC_LABELS = TESTSET_RELEASE_DIR / "iptc_labels.csv"

DISTILLATION_LOGITS_DIR = ZENODO_DIR / "distillation_logits"              # <corpus>.parquet with text and logits
HELDOUT_LLM_CHECK_SET = DISTILLATION_LOGITS_DIR / "heldout_llm_check_set.csv"

RELEASED_PREDICTIONS_DIR = ZENODO_DIR / "predictions"                     # <set>/<public run>.parquet
RUNS_TABLE = RELEASED_PREDICTIONS_DIR / "runs.csv"

ANNOTATIONS_DIR = ZENODO_DIR / "annotations"
ARTICLE_AUDIT_DIR = ANNOTATIONS_DIR / "article_audit"
BLIND_DOUBLE_ANNOTATION_DIR = ANNOTATIONS_DIR / "blind_double_annotation"
MAPPING_AUDIT_DIR = ANNOTATIONS_DIR / "mapping_audit"

RELEASED_MODELS_DIR = ZENODO_DIR / "models"                               # statickd/, statickd_compact/

# ----------------------------------------------------------------------------- measurements shipped with the code
MEASUREMENTS_DIR = REPOSITORY_DIR / "results" / "measurements"
CPU_BENCHMARK = MEASUREMENTS_DIR / "cpu_benchmark.jsonl"
CPU_PROFILE = MEASUREMENTS_DIR / "cpu_profile.jsonl"
TRAINING_LOGS = MEASUREMENTS_DIR / "training_logs.json"                   # history and timing of every trained run
BASELINE_GRID = MEASUREMENTS_DIR / "baseline_grid.jsonl"
BASELINE_GRID_BEST = MEASUREMENTS_DIR / "baseline_grid_best.json"
TEACHER_LABELING_TIME = MEASUREMENTS_DIR / "teacher_labeling_time.json"
ENVIRONMENT = MEASUREMENTS_DIR / "environment.json"

# ----------------------------------------------------------------------------- reference tables (in the package)
IPTC_TREE = PACKAGE_REFERENCE_DIR / "mediatopic_en-GB.json"              # IPTC Media Topic tree (en-GB)
MAPPING_TABLE = PACKAGE_REFERENCE_DIR / "mapping_table.csv"              # section names -> IPTC (from iptc_map.py)
MAPPING_REVIEW_RECORD = PACKAGE_REFERENCE_DIR / "mapping_review_record.json"

# ----------------------------------------------------------------------------- raw inputs (downloaded by the scripts)
EMMEDIATOPIC_PATH = RAW_DIR / "EMMediaTopic-1.0.jsonl"                    # CLARIN.SI 11356/1991, placed by hand
CCNEWS_CANDIDATES_DIR = RAW_DIR / "ccnews_candidates"                     # statickd.corpus.ccnews
CCNEWS_WARC_DIR = RAW_DIR / "ccnews_recent" / "warc"                      # statickd.testset.ccnews_warc
EXTERNAL_DIR = RAW_DIR / "testset_external"                               # statickd.testset.external
LID_MODEL = MODELS_DIR / "lid" / "lid.176.bin"                            # fastText language identification

# ----------------------------------------------------------------------------- outputs of steps that are run again
CCNEWS_DIR = PROCESSED_DIR / "ccnews"                                     # CC-News 2019-2021 corpus (no logits)
TEACHER_LABELS_DIR = PROCESSED_DIR / "teacher_labels"                     # scripts/label_with_teacher.py
TOKEN_CACHE_DIR = PROCESSED_DIR / "token_cache"
TESTSET_DIR = PROCESSED_DIR / "testset_jsonld"                            # test set built or rebuilt locally
UNIFIED_TEST_PATH = TESTSET_DIR / "unified_test.jsonl"
SILVER_VALIDITY_PATH = TESTSET_DIR / "validity_en_silver.jsonl"           # scripts/validity_silver.py
EARLY_DEVELOPMENT_SAMPLE = PROCESSED_DIR / "llm_test.jsonl"               # not released; used only if present

STUDENTS_DIR = MODELS_DIR / "students"                                    # every StaticKD training run
LOCAL_FINAL_MODELS_DIR = MODELS_DIR / "final"                             # statickd/, statickd_compact/ built locally
BASELINES_DIR = MODELS_DIR / "baselines"
SDSTYLE_MODELS_DIR = MODELS_DIR / "sdstyle"                               # Sparse-Distillation-style baseline
ADDITIONAL_MODELS_DIR = MODELS_DIR / "additional"                         # linear-head Model2Vec, int8 variants, 20k ablation

PREDICTIONS = PREDICTIONS_DIR                                             # <internal run>__<set>.npz written by the code
FIGURES_DIR = FINAL_DIR / "figures"
TABLES_DIR = FINAL_DIR / "paper_generated"                                # LaTeX numbers and table bodies
PAPER_NUMBERS = FINAL_DIR / "paper_numbers.json"
ANALYSES_DIR = RESULTS_DIR / "analyses"                                   # outputs of scripts/analyses/
LABEL_CHECKS_DIR = RESULTS_DIR / "label_checks"                           # outputs of scripts/label_checks/


def released_or_local(local: Path, released: Path) -> Path:
    """The local output of a step when it exists, otherwise the released file."""
    return local if local.exists() else released


# The released StaticKD models, unless the final models were built again locally (notebook Section 6.2)
FINAL_MODELS_DIR = LOCAL_FINAL_MODELS_DIR if (LOCAL_FINAL_MODELS_DIR / "statickd" / "model.npz").exists() else RELEASED_MODELS_DIR

# Columns of the released test-set manifest that the code reads (released name -> name in the code)
MANIFEST_COLUMNS = {
    "doc_id": "doc_id", "source": "source", "label_origin": "label_origin", "lang": "lang", "label": "label",
    "label_id": "label_id", "original_label": "original_label", "url": "url", "domain": "domain",
    "warc_file": "warc_file", "source_row_id": "source_row_id", "text": "text", "text_sha1": "text_sha1",
    "n_words": "n_words",
}
