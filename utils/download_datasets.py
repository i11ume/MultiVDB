"""Download and read the five additional BEIR datasets used in the paper."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


DATASETS = ("arguana", "scidocs", "fiqa", "quora", "fever")
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"


def _dataset_dir(name: str, data_dir) -> Path:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    return Path(data_dir).expanduser().resolve() / name


def download_dataset(name: str, data_dir=DATA_DIR) -> Path:
    """Download the official BEIR ZIP and return its extracted dataset directory.

    Existing datasets are reused. Extraction finishes in a temporary directory
    before the dataset is moved into place, so an interrupted download can be
    retried with the same command.
    """
    destination = _dataset_dir(name, data_dir)
    required = ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")
    if destination.exists():
        for filename in required:
            if not (destination / filename).is_file():
                raise FileNotFoundError(
                    f"incomplete dataset: {destination / filename}; "
                    "move the incomplete directory aside and retry"
                )
        print(f"Using {destination}", flush=True)
        return destination

    staging_root = destination.parent / ".tmp"
    staging_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{name}-", dir=staging_root) as temporary:
        archive = Path(temporary) / f"{name}.zip"
        url = f"{BASE_URL}/{name}.zip"
        print(f"Downloading {url}", flush=True)
        with urlopen(url, timeout=60) as response, archive.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        print(f"Extracting {name}", flush=True)
        with ZipFile(archive) as bundle:
            bundle.extractall(temporary)
        extracted = Path(temporary) / name
        for filename in required:
            if not (extracted / filename).is_file():
                raise FileNotFoundError(f"missing BEIR file: {extracted / filename}")
        extracted.rename(destination)
    print(f"Ready: {destination}", flush=True)
    return destination


def iter_corpus(name: str, data_dir=DATA_DIR):
    """Yield raw corpus records in file order, preserving ``_id``, title and text.

    Read locally downloaded files without loading the full corpus into memory.
    """
    with (_dataset_dir(name, data_dir) / "corpus.jsonl").open(encoding="utf8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_qrels(name: str, split: str = "test", data_dir=DATA_DIR) -> dict:
    """Return ``query_id -> {document_id: relevance_score}`` for a local split."""
    qrels = {}
    filename = _dataset_dir(name, data_dir) / "qrels" / f"{split}.tsv"
    with filename.open(encoding="utf8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    return qrels


def load_queries(name: str, split: str = "test", data_dir=DATA_DIR) -> dict:
    """Return ``query_id -> text`` for queries present in the selected qrels."""
    query_ids = load_qrels(name, split=split, data_dir=data_dir)
    queries = {}
    with (_dataset_dir(name, data_dir) / "queries.jsonl").open(encoding="utf8") as handle:
        for line in handle:
            if line.strip():
                query = json.loads(line)
                query_id = str(query["_id"])
                if query_id in query_ids:
                    queries[query_id] = query["text"]
    return queries


def load_dataset(name: str, split: str = "test", data_dir=DATA_DIR) -> tuple:
    """Return BEIR-style ``(corpus, queries, qrels)`` dictionaries from local files.

    Corpus values contain ``title`` and ``text``; all dictionary IDs are strings.
    Use ``iter_corpus`` for large corpora such as FEVER to limit memory usage.
    """
    corpus = {
        str(document["_id"]): {
            "title": document.get("title", ""),
            "text": document["text"],
        }
        for document in iter_corpus(name, data_dir=data_dir)
    }
    queries = load_queries(name, split=split, data_dir=data_dir)
    qrels = load_qrels(name, split=split, data_dir=data_dir)
    return corpus, queries, qrels


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", choices=DATASETS, default=DATASETS,
        help="datasets to download (default: all five)",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR,
        help="parent directory for dataset folders (default: repository data/)",
    )
    args = parser.parse_args(argv)
    for name in args.datasets:
        download_dataset(name, data_dir=args.data_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
