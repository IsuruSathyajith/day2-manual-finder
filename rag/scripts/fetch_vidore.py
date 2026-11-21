"""Fetch ViDoRe v3 Industrial labels (pinned revision), a corpus_id -> (doc, page) map, and three small PDFs.

The page map is read column-wise over HTTP from the corpus parquet shards (no 2 GB image download).
  python -m scripts.fetch_vidore
"""
from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, snapshot_download

from app.config import get_settings

REPO = "vidore/vidore_v3_industrial"
REV = "233d20721f4deb392a09a86cca01761adbc91157"
PDFS = ["TO_00-25-172CL-1.pdf", "TO_00-25-172CL-3.pdf", "TO_00-25-172CL-5.pdf"]


def main() -> None:
    s = get_settings()
    out = s.data_dir / "vidore"
    snapshot_download(REPO, repo_type="dataset", revision=REV, local_dir=str(out),
                      allow_patterns=["queries/*", "qrels/*", "documents_metadata/*", "pdfs/metadata.csv"]
                      + [f"pdfs/{p}" for p in PDFS])
    fs = HfFileSystem()
    shards = fs.glob(f"datasets/{REPO}@{REV}/corpus/*.parquet")
    cmap = pd.concat(pq.read_table(f, columns=["corpus_id", "doc_id", "page_number_in_doc"], filesystem=fs).to_pandas()
                     for f in shards)
    cmap.to_csv(out / "corpus_map.csv", index=False)
    print(f"ok: {len(cmap)} pages mapped; PDFs: {', '.join(PDFS)} -> {out}")


if __name__ == "__main__":
    main()
