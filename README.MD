# MultiVDB

Code for *Integrating Multiple Heterogeneous Vector Databases with Sparse
Anchors*.

The paper uses SciFact, ArguAna, SCIDOCS, FiQA, Quora, and FEVER from the
[BEIR benchmark](https://github.com/beir-cellar/beir). The repository bundles
SciFact data and embeddings for Gemini, OpenAI, GTE, and Qwen. The other five
datasets can be downloaded with the script below.

## Repository layout

- `data/scifact/`: corpus, queries, qrels, and aligned embeddings.
- `method/`: RidgeMap, CCA, GW, MLP, HMoE, and LA2M.
- `planner/`: Random, MinHop, MST, and Plan.
- `utils/`: data loading, validation, retrieval, and metrics.
- `utils/download_datasets.py`: download and read the five additional BEIR datasets.
- `exp/exp1.py`: pairwise integration experiment.
- `exp/exp2.py`: multi-VDB integration experiment.

## Setup

Install the dependencies and validate the SciFact files:

```bash
python -m pip install -r requirements.txt
python -m utils.data_loader
```

HMoE requires PyTorch.

## Download additional datasets

Run from the repository root using Python 3.9 or later. The download and raw-data
loading script uses only the Python standard library, so it does not require
installing the experiment dependencies.

Download all five datasets from the
[official BEIR archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/):

```bash
python -m utils.download_datasets
```

Download selected datasets, or choose a different parent directory:

```bash
python -m utils.download_datasets --datasets arguana scidocs fiqa quora
python -m utils.download_datasets --datasets fever --data-dir /path/to/datasets
```

Each dataset is saved under `data/<dataset>/` by default, with the original BEIR
files `corpus.jsonl`, `queries.jsonl`, and `qrels/<split>.tsv`. Existing downloads
are reused; interrupted downloads can be retried with the same command. Temporary
archives are removed after extraction. These five default dataset directories are
ignored by Git. Keep custom download directories outside the repository.

| Dataset | Available qrels splits |
| --- | --- |
| `arguana` | `test` |
| `scidocs` | `test` |
| `fiqa` | `train`, `dev`, `test` |
| `quora` | `dev`, `test` |
| `fever` | `train`, `dev`, `test` |

Other Python scripts can download and load the data directly:

```python
from utils.download_datasets import download_dataset, load_dataset

download_dataset("fiqa")  # Reuses data/fiqa/ if already downloaded.
corpus, queries, qrels = load_dataset("fiqa", split="test")
# corpus[document_id] = {"title": ..., "text": ...}
# queries[query_id] = query text (only queries in the selected split)
# qrels[query_id][document_id] = integer relevance score
```

All dictionary IDs are strings. Loaders read local files; call `download_dataset`
first if necessary. Pass the same `data_dir="/path/to/datasets"` to the download
and loading functions when using a custom location. Missing splits raise
`FileNotFoundError`.

The official ArguAna test qrels contain five document IDs absent from its corpus.
The loader preserves these original judgments without filtering them.

FEVER's archive is approximately 1.2 GB and its corpus contains over five million
documents. Use `iter_corpus` to process its corpus one record at a time instead of
loading the full corpus into memory:

```python
from utils.download_datasets import iter_corpus, load_queries, load_qrels

queries = load_queries("fever", split="test")
qrels = load_qrels("fever", split="test")
for document in iter_corpus("fever"):
    document_id = document["_id"]
    text = document.get("title", "") + " " + document["text"]
    # Encode or process this document here.
```

These downloads provide raw text and relevance judgments. The existing `exp1`
and `exp2` scripts use the bundled SciFact embeddings; running vector integration
experiments on the new datasets requires generating aligned embeddings and
configuring the experiment loaders for them.

## Exp1

Run RidgeMap on the configured model pairs and anchor fractions:

```bash
python exp/exp1.py
```

Run all pairwise mapping methods:

```bash
python exp/exp1.py --methods cca gw mlp hmoe la2m ridge_map
```

Outputs are written to `output/exp1/` as `config.json`, `log.txt`, and
`results.csv`.

## Exp2

Run RidgeMap with all planners:

```bash
python exp/exp2.py
```

Run RidgeMap and LA2M:

```bash
python exp/exp2.py --methods ridge_map la2m
```

Outputs are written to `output/exp2/` as `config.json`, `log.txt`,
`results.csv`, and `plans.json`.
