"""Draws the samples of the article-level audit and of the blind double annotation again from the test-set manifest
and checks that they contain the released articles in the released order.

Audit (protocol Section 2): the 8,650 test articles with editorial labels, stratified by source (ccnews_jsonld 200,
l3cube_indic 70, bangla_plos 15, indonews 15). Within each source in this order the articles are sorted by doc_id
and drawn without replacement with numpy.random.default_rng(20261118).choice; the 300 drawn articles are shuffled
with the same generator and numbered A001 to A300.

Blind double annotation: the editorial-label articles outside the audit sample, with numpy.random.default_rng(20261123).
For each source in the order above, its articles (in test-set order) are permuted once; the first 67, 23, 5, 5 form
the sample and the next 6, 2, 1, 1 the calibration articles. The 100 sample articles and the 10 calibration
articles are then renumbered with a permutation from numpy.random.default_rng(20261128) each (N001 to N100, K01 to
K10).

Usage: python scripts/label_checks/draw_samples.py
Output: LABEL_CHECKS_DIR/audit_sample.csv, blind_double_annotation_sample.csv, calibration_sample.csv (doc_id,
source, lang, editorial label), and the result of the check on the console.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from statickd import annotations as ann  # noqa: E402
from statickd.data import load_unified_test  # noqa: E402
from statickd.paths import LABEL_CHECKS_DIR  # noqa: E402

AUDIT_SEED = 20261118
BLIND_SEED = 20261123
RENUMBER_SEED = 20261128
BLIND_STRATA = {"ccnews_jsonld": 67, "l3cube_indic": 23, "bangla_plos": 5, "indonews": 5}
CALIBRATION_STRATA = {"ccnews_jsonld": 6, "l3cube_indic": 2, "bangla_plos": 1, "indonews": 1}
COLUMNS = ["item_id", "doc_id", "source", "lang", "label"]


def audit_sample(test: pd.DataFrame) -> pd.DataFrame:
    pop = test[test["label_origin"].isin(ann.AUDIT_ORIGINS)]
    rng = np.random.default_rng(AUDIT_SEED)
    parts = []
    for src, n in ann.AUDIT_STRATA.items():
        s = pop[pop["source"] == src].sort_values("doc_id").reset_index(drop=True)
        idx = rng.choice(len(s), size=n, replace=False)
        parts.append(s.iloc[np.sort(idx)])
    sample = pd.concat(parts, ignore_index=True)
    sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    sample["item_id"] = [f"A{i:03d}" for i in range(1, len(sample) + 1)]
    return sample[COLUMNS]


def renumber(df: pd.DataFrame, prefix: str, width: int) -> pd.DataFrame:
    perm = np.random.default_rng(RENUMBER_SEED).permutation(len(df))
    df = df.assign(item_id=[f"{prefix}{int(perm[i]) + 1:0{width}d}" for i in range(len(df))])
    return df.sort_values("item_id").reset_index(drop=True)[COLUMNS]


def blind_double_sample(test: pd.DataFrame, audit_doc_ids) -> tuple[pd.DataFrame, pd.DataFrame]:
    pop = test[(test["label_origin"] != "human_annotation") & ~test["doc_id"].isin(set(audit_doc_ids))]
    rng = np.random.default_rng(BLIND_SEED)
    picked, calib = [], []
    for src, k in BLIND_STRATA.items():
        g = pop[pop["source"] == src]
        idx = rng.permutation(len(g))
        picked.append(g.iloc[idx[:k]])
        calib.append(g.iloc[idx[k:k + CALIBRATION_STRATA[src]]])
    sample = pd.concat(picked).reset_index(drop=True)
    cal = pd.concat(calib).reset_index(drop=True)
    return renumber(sample, "N", 3), renumber(cal, "K", 2)


def same(drawn: pd.DataFrame, released: pd.DataFrame, id_col: str) -> bool:
    return (len(drawn) == len(released) and (drawn["item_id"].to_numpy() == released[id_col].to_numpy()).all()
            and (drawn["doc_id"].to_numpy() == released["doc_id"].to_numpy()).all())


def main():
    test = load_unified_test()
    audit = audit_sample(test)
    sample, cal = blind_double_sample(test, audit["doc_id"])
    LABEL_CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    for df, name in ((audit, "audit_sample.csv"), (sample, "blind_double_annotation_sample.csv"),
                     (cal, "calibration_sample.csv")):
        df.to_csv(LABEL_CHECKS_DIR / name, index=False, encoding="utf-8")
    checks = {"audit sample = audit_items.csv": same(audit, ann.audit_items(), "audit_item_id"),
              "blind double annotation sample = article_labels.csv": same(sample, ann.blind_double_labels(),
                                                                         "annotation_item_id"),
              "calibration sample = calibration_labels.csv": same(cal, ann.calibration_labels(), "calibration_item_id")}
    for k, v in checks.items():
        print(f"{k}: {'yes' if v else 'NO'}")
    print("wrote the samples to results/label_checks")
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
