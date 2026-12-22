"""Rebuild the texts of the test set (12,744 articles) from their original sources, then verify them.

The data record releases the texts in testset_manifest/test_manifest.csv, together with the source, label, URL
or source row, WARC file, and the SHA-1 hash of the whitespace-normalized text of every article. This script is
the alternative to the released texts: it fetches exactly these articles again from their original sources and
rebuilds their texts with the extraction code of the construction pipeline (statickd.testset), so that every
hash can be checked. It never reads the released texts and does not sample: the output holds the manifest's
articles in the manifest's order, which is the row order of the released predictions.

  * CC-NEWS 2024-2026 (source ccnews_jsonld): every page is read again from the Common Crawl WARC file
    that the manifest names, selected by URL, and passed through the JSON-LD extraction of
    statickd.testset.jsonld (articleBody, or the page's main text by trafilatura when articleBody is
    missing or shorter than 30 words).
  * Public datasets (MasakhaNEWS, MN-DS, L3Cube-IndicNews, Bangla news, IndoNews): the raw files are loaded
    with statickd.testset.unified.load_external, and every row is matched by the hash of its text.

The text of an article is its headline and body as in the construction pipeline, cut to the first 512 words
(2,000 characters for scripts written without spaces).

Usage (from the repository root):
    python -m statickd.testset.external               # public datasets -> data/raw/testset_external/
    python scripts/rebuild_testset.py --download      # CC-NEWS WARC files (32 files, about 34 GB)
    python scripts/rebuild_testset.py --workers 8     # rebuild and verify

Output: data/processed/testset_jsonld/unified_test.jsonl (and unified_test_missing.csv if articles are missing).
The loaders read this file only when the released manifest is not present.
"""
import argparse
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

from statickd.config import truncate_words  # noqa: E402
from statickd.paths import CCNEWS_WARC_DIR, CCNEWS_WARC_FILES, TEST_MANIFEST, UNIFIED_TEST_PATH  # noqa: E402
from statickd.testset.silver import NO_SPACE  # noqa: E402
from verify_testset import read_manifest, text_hash, verify  # noqa: E402

CCNEWS_SOURCE = "ccnews_jsonld"
OUTPUT_COLUMNS = ["doc_id", "source", "label_origin", "lang", "label", "label_id", "original_label", "headline",
                  "text", "url", "domain"]


def test_text(headline: str, body: str, lang: str) -> str:
    """Headline + body and truncation, exactly as statickd.testset.silver and statickd.testset.unified."""
    text = f"{headline}\n\n{body}" if headline and not body.startswith(headline) else body
    return text[:2000] if lang in NO_SPACE else truncate_words(text)


def warc_path(name: str) -> str:
    """Common Crawl path of a CC-NEWS WARC file, e.g. CC-NEWS-20240116064842-01798 (as in ccnews_warc_files.csv)."""
    if CCNEWS_WARC_FILES.exists():
        listed = pd.read_csv(CCNEWS_WARC_FILES).set_index("warc_file")["path"]
        if name in listed:
            return listed[name]
    stamp = name.split("-")[2]
    return f"crawl-data/CC-NEWS/{stamp[:4]}/{stamp[4:6]}/{name}.warc.gz"


# ----------------------------------------------------------------------------- CC-NEWS
def read_warc(job: tuple[str, dict]) -> list[dict]:
    """Re-extract the wanted pages of one WARC file. `wanted` maps URL -> (lang, text_sha1)."""
    from warcio.archiveiterator import ArchiveIterator

    from statickd.testset.jsonld import article_text, news_article

    name, wanted = job
    found = {}
    with open(CCNEWS_WARC_DIR / f"{name}.warc.gz", "rb") as fh:
        for rec in ArchiveIterator(fh):
            if rec.rec_type != "response" or not rec.http_headers:
                continue
            url = rec.rec_headers.get_header("WARC-Target-URI")
            if url not in wanted or found.get(url, {}).get("match"):
                continue
            if rec.http_headers.get_statuscode() != "200" or "html" not in (rec.http_headers.get_header("Content-Type") or ""):
                continue
            html = rec.content_stream().read()
            art, _ = news_article(html)
            if art is None:
                continue
            headline, body, _ = article_text(art, html)
            if not body:
                continue
            lang, sha1 = wanted[url]
            text = test_text(headline, body, lang)
            row = {"url": url, "headline": headline, "text": text, "match": text_hash(text) == sha1}
            if url not in found or row["match"]:  # the first extracted copy, unless a later copy matches
                found[url] = row
    return list(found.values())


def rebuild_ccnews(manifest: pd.DataFrame, workers: int) -> pd.DataFrame:
    cc = manifest[manifest["source"] == CCNEWS_SOURCE]
    jobs = [(name, {u: (l, h) for u, l, h in zip(g["url"], g["lang"], g["text_sha1"])})
            for name, g in cc.groupby("warc_file")]
    missing = [n for n, _ in jobs if not (CCNEWS_WARC_DIR / f"{n}.warc.gz").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} WARC files are missing in {CCNEWS_WARC_DIR}; run with --download first")
    rows = []
    with Pool(workers) as pool:
        for i, part in enumerate(pool.imap_unordered(read_warc, jobs), 1):
            rows += part
            print(f"  WARC files read: {i}/{len(jobs)}", flush=True)
    found = pd.DataFrame(rows, columns=["url", "headline", "text", "match"])
    return cc[["doc_id", "url"]].merge(found, on="url", how="inner")[["doc_id", "headline", "text"]]


# ----------------------------------------------------------------------------- public datasets
def rebuild_external(manifest: pd.DataFrame) -> pd.DataFrame:
    from statickd.testset.unified import load_external

    ext = manifest[manifest["source"] != CCNEWS_SOURCE]
    raw = load_external()
    raw = raw[raw["source"].isin(set(ext["source"]))]
    lang_of = dict(zip(ext["doc_id"], ext["lang"]))
    wanted = {(s, h): d for d, s, h in zip(ext["doc_id"], ext["source"], ext["text_sha1"])}
    rows, done = [], set()
    for source, lang, headline, body in zip(raw["source"], raw["lang"], raw["headline"], raw["body"]):
        text = test_text(headline, body, lang)
        doc_id = wanted.get((source, text_hash(text)))
        if doc_id is not None and doc_id not in done and lang == lang_of[doc_id]:
            rows.append({"doc_id": doc_id, "headline": headline, "text": text})
            done.add(doc_id)
    return pd.DataFrame(rows, columns=["doc_id", "headline", "text"])


# ----------------------------------------------------------------------------- main
def download_warcs(manifest: pd.DataFrame) -> None:
    from statickd.testset.ccnews_warc import download

    CCNEWS_WARC_DIR.mkdir(parents=True, exist_ok=True)
    names = sorted(set(manifest.loc[manifest["source"] == CCNEWS_SOURCE, "warc_file"]))
    for name in names:
        print(json.dumps(download(warc_path(name))), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(TEST_MANIFEST))
    parser.add_argument("--out", default=str(UNIFIED_TEST_PATH))
    parser.add_argument("--download", action="store_true", help="download the CC-NEWS WARC files and stop")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sources", nargs="*", help="rebuild only these sources (for a quick check)")
    args = parser.parse_args()

    manifest = read_manifest(args.manifest)
    if args.download:
        download_warcs(manifest)
        return
    if args.sources:
        manifest = manifest[manifest["source"].isin(args.sources)].reset_index(drop=True)
    parts = []
    if (manifest["source"] == CCNEWS_SOURCE).any():
        print("CC-NEWS: reading the WARC files ...", flush=True)
        parts.append(rebuild_ccnews(manifest, args.workers))
    if (manifest["source"] != CCNEWS_SOURCE).any():
        print("public datasets: matching the raw rows ...", flush=True)
        parts.append(rebuild_external(manifest))
    texts = pd.concat(parts, ignore_index=True)

    meta = [c for c in OUTPUT_COLUMNS if c in manifest.columns and c not in ("headline", "text")]
    extra = [c for c in manifest.columns if c not in OUTPUT_COLUMNS and c not in ("text_sha1", "warc_file", "source_row_id", "n_words")]
    test = manifest[meta + extra].merge(texts, on="doc_id", how="inner")  # keeps the manifest order
    test["label_id"] = test["label_id"].astype(int)
    test = test[[c for c in OUTPUT_COLUMNS if c in test.columns] + extra]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    test.to_json(out, orient="records", lines=True, force_ascii=False)
    missing = manifest[~manifest["doc_id"].isin(test["doc_id"])]
    if len(missing):
        missing[["doc_id", "source", "url"]].to_csv(out.with_name(out.stem + "_missing.csv"), index=False)
        print(f"WARNING: {len(missing)} articles could not be rebuilt (listed in {out.stem}_missing.csv). The stored "
              "predictions are aligned with the complete manifest, so scores from them need all articles.")
    print(f"wrote {len(test):,} articles to {out}")
    verify(manifest, test)


if __name__ == "__main__":
    main()
