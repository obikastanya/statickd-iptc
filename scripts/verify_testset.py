"""Check a rebuilt test set against the released manifest (text hashes and labels).

The manifest is testset_manifest/test_manifest.csv of the data record. Its `text_sha1` is the SHA-1 of the
whitespace-normalized text: sha1(" ".join(text.split())).

Usage (from the repository root):
    python scripts/verify_testset.py [--manifest <record>/testset_manifest/test_manifest.csv]
                                     [--rebuilt data/processed/testset_jsonld/unified_test.jsonl]
"""
import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from statickd.paths import MANIFEST_COLUMNS, TEST_MANIFEST, UNIFIED_TEST_PATH  # noqa: E402

COL = MANIFEST_COLUMNS


def text_hash(text: str) -> str:
    """SHA-1 of the whitespace-normalized text, as stored in the manifest."""
    return hashlib.sha1(" ".join(text.split()).encode("utf8")).hexdigest()


def read_manifest(path) -> pd.DataFrame:
    """The manifest with the column names used by the code (see statickd.paths.MANIFEST_COLUMNS), without the
    released texts, so that a check never compares a text with itself."""
    manifest = pd.read_csv(path, dtype=str, keep_default_na=False)
    return manifest.rename(columns={v: k for k, v in COL.items()}).drop(columns=["text"], errors="ignore")


def verify(manifest: pd.DataFrame, rebuilt: pd.DataFrame) -> dict:
    """Compare a rebuilt test set with the manifest.

    By text hash: how many manifest articles occur in the rebuilt set, whatever their doc_id (this also
    checks a set rebuilt with the full construction pipeline, which samples again). By doc_id: whether the
    rebuilt set has the manifest's articles in the manifest's order, which the stored predictions need."""
    rebuilt = rebuilt.assign(text_sha1_rebuilt=rebuilt["text"].map(text_hash)).reset_index(drop=True)
    by_hash = manifest.merge(rebuilt[["text_sha1_rebuilt", "label"]].drop_duplicates("text_sha1_rebuilt"),
                             left_on="text_sha1", right_on="text_sha1_rebuilt", how="left", suffixes=("", "_rebuilt"))
    found = by_hash["text_sha1_rebuilt"].notna()
    same_label = (by_hash["label"] == by_hash["label_rebuilt"]) & found
    same_order = (len(rebuilt) == len(manifest)
                  and rebuilt["doc_id"].astype(str).tolist() == manifest["doc_id"].tolist()
                  and rebuilt["text_sha1_rebuilt"].tolist() == manifest["text_sha1"].tolist())
    out = {"manifest": len(manifest), "rebuilt": len(rebuilt), "found_by_hash": int(found.sum()),
           "same_label": int(same_label.sum()), "same_articles_in_manifest_order": bool(same_order)}
    print(f"manifest articles:                  {out['manifest']:,}")
    print(f"rebuilt articles:                   {out['rebuilt']:,}")
    print(f"manifest articles found by hash:    {out['found_by_hash']:,} ({found.mean():.2%})")
    print(f"... of these with the same label:   {out['same_label']:,}")
    print(f"same articles in manifest order:    {same_order}")
    if not found.all():
        print("manifest articles not found, per source:")
        print(by_hash[~found].groupby("source").size().rename("articles").to_string())
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(TEST_MANIFEST))
    parser.add_argument("--rebuilt", default=str(UNIFIED_TEST_PATH))
    args = parser.parse_args()
    rebuilt = pd.read_json(args.rebuilt, lines=True, dtype={"doc_id": str, "label": str})
    verify(read_manifest(args.manifest), rebuilt)


if __name__ == "__main__":
    main()
