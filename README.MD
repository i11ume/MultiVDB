# MultiVDB

Code for *Integrating Multiple Heterogeneous Vector Databases with Sparse
Anchors*.

The repository uses SciFact from the [BEIR benchmark](https://github.com/beir-cellar/beir).
The included embedding spaces are Gemini, OpenAI, GTE, and Qwen.

## Repository layout

- `data/scifact/`: corpus, queries, qrels, and aligned embeddings.
- `method/`: RidgeMap, CCA, GW, MLP, HMoE, and LA2M.
- `planner/`: Random, MinHop, MST, and Plan.
- `utils/`: data loading, validation, retrieval, and metrics.
- `exp/exp1.py`: pairwise integration experiment.
- `exp/exp2.py`: multi-VDB integration experiment.

## Setup

Install the dependencies and validate the SciFact files:

```bash
python -m pip install -r requirements.txt
python -m utils.data_loader
```

HMoE requires PyTorch.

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
