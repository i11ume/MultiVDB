#!/usr/bin/env python3
"""Exp2: SciFact multi-VDB integration."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exp.common import (DATASET, ensure_dir, filter_qrels_to_rows,
                        prepare_run_config, read_csv, read_json,
                        transform_in_chunks, validate_retrieval_args,
                        write_csv, write_json)
from method import (MULTIVDB_METHOD_NAMES, canonical_method_name,
                    create_method, fit_metadata, method_display_name)
from planner import (PLANNER_NAMES, construct_component_bridge_anchors,
                     construct_single_parent_bridge_anchors, get_planner)
from planner.base import edge_key, target_is_unit_normalised
from utils.beir_data import build_eval_index
from utils.data_loader import load_corpus, load_queries, validate_data
from utils.retrieval import (merge_error, rank_metrics_at_ks,
                             set_faiss_num_threads)


BUDGETS = {
    "low": {
        "train_pool": 1024,
        "test_pool": 1024,
        "edge_anchor_counts": (16, 32, 64, 128),
    },
    "mid": {
        "train_pool": 2048,
        "test_pool": 1024,
        "edge_anchor_counts": (32, 64, 128, 256),
    },
    "high": {
        "train_pool": 4096,
        "test_pool": 2048,
        "edge_anchor_counts": (64, 128, 256, 512),
    },
}
DEFAULT_NODE_COUNTS = (4, 8, 16, 32, 64)
TARGET_MODEL = "qwen"
SOURCE_MODELS = ("gte", "openai", "gemini")


class _IdentityMap:
    def transform(self, source):
        return np.asarray(source, dtype=np.float32)


def _stable_edge_rng(seed: int, u: str, v: str):
    key = f"{seed}:{':'.join(sorted((u, v)))}"
    stable_hash = int(hashlib.md5(key.encode("utf8")).hexdigest()[:12], 16)
    return np.random.default_rng(stable_hash)


def _split_pools(n_docs: int, budget: Dict, seed: int):
    requested_train = int(budget["train_pool"])
    requested_test = int(budget["test_pool"])
    if requested_train + requested_test < n_docs:
        n_train, n_test = requested_train, requested_test
    else:
        # SciFact is smaller than the Quora/FEVER corpora used in paper Exp2.
        # Keep the paper's training pool (which controls every edge budget) and
        # shrink only the held-out merge-error pool, leaving one other row.
        n_train = min(requested_train, n_docs - 2)
        n_test = min(requested_test, n_docs - n_train - 1)

    permutation = np.random.default_rng(seed * 7919 + 101).permutation(n_docs)
    train_pool = np.sort(permutation[:n_train])
    test_pool = np.sort(permutation[n_train:n_train + n_test])
    return train_pool, test_pool


def _node_models(n_nodes: int):
    node_ids = [f"node_{index:02d}" for index in range(n_nodes)]
    models = {node_ids[0]: TARGET_MODEL}
    for index, node_id in enumerate(node_ids[1:]):
        models[node_id] = SOURCE_MODELS[index % len(SOURCE_MODELS)]
    return node_ids, models


def _build_graph(
    node_ids,
    node_models,
    *,
    edge_factor: int,
    graph_seed: int,
    train_pool: np.ndarray,
    edge_anchor_counts,
):
    rng = np.random.default_rng(graph_seed * 7919 + 211)
    candidates = sorted(
        edge_key(u, v)
        for u, v in itertools.combinations(node_ids, 2)
        if node_models[u] != node_models[v]
    )
    candidate_set = set(candidates)

    selected = set()
    for index, child in enumerate(node_ids[1:], start=1):
        parents = [
            parent
            for parent in node_ids[:index]
            if node_models[parent] != node_models[child]
        ]
        if not parents:
            raise RuntimeError(f"cannot connect {child} to an earlier cross-model node")
        selected.add(edge_key(parents[int(rng.integers(len(parents)))], child))

    target_edges = min(
        len(candidates),
        max(len(node_ids) - 1, int(edge_factor) * len(node_ids)),
    )
    remaining = sorted(candidate_set - selected)
    rng.shuffle(remaining)
    selected.update(remaining[:max(0, target_edges - len(selected))])

    edges = {}
    adjacency = {node_id: set() for node_id in node_ids}
    for u, v in sorted(selected):
        edge_rng = _stable_edge_rng(graph_seed, u, v)
        anchor_count = int(
            edge_anchor_counts[int(edge_rng.integers(len(edge_anchor_counts)))]
        )
        anchor_count = min(anchor_count, len(train_pool))
        anchor_rows = np.sort(
            edge_rng.choice(train_pool, size=anchor_count, replace=False)
        ).astype(np.int64)
        edges[(u, v)] = {
            "m_train": int(anchor_count),
            "rows_train": anchor_rows,
        }
        adjacency[u].add(v)
        adjacency[v].add(u)
    return {"edges": edges, "adj": adjacency}


def _build_node_rows(index_rows, node_ids, graph, *, shard_seed: int):
    rng = np.random.default_rng(shard_seed * 7919 + 307)
    shards = np.array_split(rng.permutation(index_rows), len(node_ids))
    rows = {
        node_id: set(int(row) for row in shard)
        for node_id, shard in zip(node_ids, shards)
    }
    for (u, v), edge in graph["edges"].items():
        anchor_rows = set(int(row) for row in edge["rows_train"])
        rows[u].update(anchor_rows)
        rows[v].update(anchor_rows)
    return {
        node_id: np.asarray(sorted(node_rows), dtype=np.int64)
        for node_id, node_rows in rows.items()
    }


def _fit_maps(
    *,
    method_name: str,
    method_seed: int,
    planner_name: str,
    steps,
    graph,
    embeddings_by_node,
    rows_by_node,
    target_id: str,
    target_unit: bool,
    chunk_size: int,
):
    maps = {target_id: _IdentityMap()}
    records = []
    total_fit_seconds = 0.0
    use_full_corpus = canonical_method_name(method_name) == "la2m"
    component_parts = None
    if use_full_corpus:
        target_rows = rows_by_node[target_id]
        component_parts = [
            np.ascontiguousarray(
                embeddings_by_node[target_id][target_rows],
                dtype=np.float32,
            )
        ]

    for order, step in enumerate(steps, start=1):
        started = time.perf_counter()
        if planner_name == "plan":
            source_anchors, target_anchors, stats = construct_component_bridge_anchors(
                parent_set=step.parent_set,
                child=step.child,
                graph=graph,
                embeddings_by_node=embeddings_by_node,
                maps=maps,
                target_id=target_id,
                target_unit=target_unit,
                renorm_single_pseudo=not use_full_corpus,
            )
        else:
            source_anchors, target_anchors, stats = construct_single_parent_bridge_anchors(
                parent=step.primary_parent,
                child=step.child,
                graph=graph,
                embeddings_by_node=embeddings_by_node,
                maps=maps,
                target_id=target_id,
            )
        if len(source_anchors) == 0:
            raise RuntimeError(f"planner produced an empty bridge for {step.child}")

        bridge_seconds = time.perf_counter() - started
        mapper = create_method(method_name, seed=method_seed + order)
        mapper_fit_started = time.perf_counter()
        if use_full_corpus:
            source_rows = rows_by_node[step.child]
            source_corpus = np.ascontiguousarray(
                embeddings_by_node[step.child][source_rows],
                dtype=np.float32,
            )
            target_corpus = np.ascontiguousarray(
                np.vstack(component_parts),
                dtype=np.float32,
            )
            mapper.fit(
                source_anchors,
                target_anchors,
                source_corpus=source_corpus,
                target_corpus=target_corpus,
            )
        else:
            source_corpus = None
            target_corpus = None
            mapper.fit(source_anchors, target_anchors)
        mapper_fit_seconds = time.perf_counter() - mapper_fit_started

        corpus_transform_seconds = 0.0
        if use_full_corpus:
            mapped_corpus, corpus_transform_seconds = transform_in_chunks(
                mapper,
                source_corpus,
                chunk_size=chunk_size,
            )
            component_parts.append(mapped_corpus)

        fit_seconds = time.perf_counter() - started
        total_fit_seconds += fit_seconds
        maps[step.child] = mapper

        record = step.to_dict()
        record.update(stats)
        record.update({
            "order": order,
            "bridge_seconds": bridge_seconds,
            "mapper_fit_seconds": mapper_fit_seconds,
            "corpus_transform_seconds": corpus_transform_seconds,
            "fit_seconds": fit_seconds,
        })
        if use_full_corpus:
            record.update({
                "pca_source_rows": int(len(source_corpus)),
                "pca_target_rows": int(len(target_corpus)),
            })
        record.update(fit_metadata(mapper))
        records.append(record)
    return maps, records, total_fit_seconds


def _materialise_entries(
    *,
    node_ids,
    target_id,
    maps,
    embeddings_by_node,
    rows_by_node,
    chunk_size: int,
):
    total_entries = sum(len(rows_by_node[node_id]) for node_id in node_ids)
    transform_seconds = 0.0
    target_dim = embeddings_by_node[target_id].shape[1]
    all_entries = np.empty((total_entries, target_dim), dtype=np.float32)
    document_rows = np.empty(total_entries, dtype=np.int64)
    offset = 0
    for node_id in node_ids:
        rows = rows_by_node[node_id]
        stop = offset + len(rows)
        if node_id == target_id:
            all_entries[offset:stop] = embeddings_by_node[node_id][rows]
        else:
            entries, elapsed = transform_in_chunks(
                maps[node_id],
                embeddings_by_node[node_id][rows],
                chunk_size=chunk_size,
            )
            transform_seconds += elapsed
            if entries.shape[1] != target_dim:
                raise ValueError(f"{node_id} did not map into the target dimension")
            all_entries[offset:stop] = entries
            del entries
        document_rows[offset:stop] = rows
        offset = stop
    return all_entries, document_rows, transform_seconds


def _merge_error_by_source(
    *,
    node_ids,
    node_models,
    target_id,
    maps,
    embeddings_by_node,
    test_pool,
    chunk_size: int,
):
    by_source = {}
    values = []
    target = embeddings_by_node[target_id][test_pool]
    transform_seconds = 0.0
    for node_id in node_ids:
        if node_id == target_id:
            continue
        predictions, elapsed = transform_in_chunks(
            maps[node_id],
            embeddings_by_node[node_id][test_pool],
            chunk_size=chunk_size,
        )
        transform_seconds += elapsed
        value = merge_error(predictions, target)
        by_source[node_id] = {
            "model": node_models[node_id],
            "merge_error": value,
        }
        values.append(value)
    return float(np.mean(values)), by_source, transform_seconds


def run_instance(
    *,
    method_name: str,
    n_nodes: int,
    graph_seed: int,
    budget_name: str,
    planners,
    edge_factor: int,
    shard_seed: Optional[int],
    ks,
    chunk_size: int,
    search_backend: str,
    hnsw_m: int,
    hnsw_ef_construction: int,
    hnsw_ef_search: int,
    query_to_relevant,
    on_planner_complete=None,
):
    budget = BUDGETS[budget_name]
    use_full_corpus = canonical_method_name(method_name) == "la2m"
    node_ids, node_models = _node_models(n_nodes)
    target_id = node_ids[0]
    corpora = {
        model: load_corpus(model)
        for model in sorted(set(node_models.values()))
    }
    target_corpus = corpora[TARGET_MODEL]
    target_queries = load_queries(TARGET_MODEL)
    train_pool, test_pool = _split_pools(len(target_corpus), budget, graph_seed)
    graph = _build_graph(
        node_ids,
        node_models,
        edge_factor=edge_factor,
        graph_seed=graph_seed,
        train_pool=train_pool,
        edge_anchor_counts=budget["edge_anchor_counts"],
    )

    index_mask = np.ones(len(target_corpus), dtype=bool)
    index_mask[test_pool] = False
    index_rows = np.flatnonzero(index_mask)
    rows_by_node = _build_node_rows(
        index_rows,
        node_ids,
        graph,
        shard_seed=graph_seed if shard_seed is None else shard_seed,
    )
    embeddings_by_node = {
        node_id: corpora[node_models[node_id]]
        for node_id in node_ids
    }
    target_unit = target_is_unit_normalised(
        embeddings_by_node[target_id][rows_by_node[target_id]]
    )
    qrels = filter_qrels_to_rows(
        query_to_relevant,
        n_docs=len(target_corpus),
        n_queries=len(target_queries),
    )

    oracle_document_rows = np.concatenate([rows_by_node[node_id] for node_id in node_ids])
    oracle_entries = np.ascontiguousarray(target_corpus[oracle_document_rows], dtype=np.float32)
    oracle_metrics = rank_metrics_at_ks(
        target_queries,
        oracle_entries,
        qrels,
        list(ks),
        metric="cosine",
        entry_doc_rows=oracle_document_rows,
        search_backend=search_backend,
        hnsw_m=hnsw_m,
        hnsw_ef_construction=hnsw_ef_construction,
        hnsw_ef_search=hnsw_ef_search,
    )
    del oracle_entries

    edge_counts = [edge["m_train"] for edge in graph["edges"].values()]
    graph_summary = {
        "num_edges": int(len(edge_counts)),
        "min_edge_anchors": int(min(edge_counts)),
        "mean_edge_anchors": float(np.mean(edge_counts)),
        "max_edge_anchors": int(max(edge_counts)),
        "train_pool_size": int(len(train_pool)),
        "test_pool_size": int(len(test_pool)),
    }
    results = []
    plans = []
    for planner_name in planners:
        build_plan = get_planner(planner_name)
        planning_started = time.perf_counter()
        steps = build_plan(
            node_ids=node_ids,
            target_id=target_id,
            graph=graph,
            seed=graph_seed,
            log=print,
        )
        planning_seconds = time.perf_counter() - planning_started
        if len(steps) != n_nodes - 1:
            raise RuntimeError(f"{planner_name} produced only {len(steps)} of {n_nodes - 1} steps")
        maps, step_records, fit_seconds = _fit_maps(
            method_name=method_name,
            method_seed=graph_seed * 1009,
            planner_name=planner_name,
            steps=steps,
            graph=graph,
            embeddings_by_node=embeddings_by_node,
            rows_by_node=rows_by_node,
            target_id=target_id,
            target_unit=target_unit,
            chunk_size=chunk_size,
        )
        entries, document_rows, materialise_seconds = _materialise_entries(
            node_ids=node_ids,
            target_id=target_id,
            maps=maps,
            embeddings_by_node=embeddings_by_node,
            rows_by_node=rows_by_node,
            chunk_size=chunk_size,
        )
        if not np.array_equal(document_rows, oracle_document_rows):
            raise RuntimeError("planner changed the unified document-entry universe")
        metrics = rank_metrics_at_ks(
            target_queries,
            entries,
            qrels,
            list(ks),
            metric="cosine",
            entry_doc_rows=document_rows,
            search_backend=search_backend,
            hnsw_m=hnsw_m,
            hnsw_ef_construction=hnsw_ef_construction,
            hnsw_ef_search=hnsw_ef_search,
        )
        num_entries = int(len(document_rows))
        del entries
        error, per_source_error, test_transform_seconds = _merge_error_by_source(
            node_ids=node_ids,
            node_models=node_models,
            target_id=target_id,
            maps=maps,
            embeddings_by_node=embeddings_by_node,
            test_pool=test_pool,
            chunk_size=chunk_size,
        )

        row = {
            "dataset": DATASET,
            "mapping": method_display_name(method_name),
            "supervision": "shared_bridge_anchors",
            "corpus_input": "full_vdb_component" if use_full_corpus else "none",
            "planner": planner_name,
            "N": int(n_nodes),
            "budget": budget_name,
            "graph_seed": int(graph_seed),
            "target_model": TARGET_MODEL,
            "merge_error": error,
            "planning_seconds": planning_seconds,
            "fit_seconds": fit_seconds,
            "transform_seconds": materialise_seconds + test_transform_seconds,
            "num_entries": num_entries,
            "n_queries": int(len(qrels)),
            "search_backend": search_backend,
            "hnsw_m": hnsw_m if search_backend == "hnsw" else "",
            "hnsw_ef_construction": hnsw_ef_construction if search_backend == "hnsw" else "",
            "hnsw_ef_search": hnsw_ef_search if search_backend == "hnsw" else "",
        }
        row.update(graph_summary)
        row.update(metrics)
        for metric_name, value in oracle_metrics.items():
            row[f"oracle_{metric_name}"] = value
            if metric_name.startswith("nDCG@"):
                k = metric_name.split("@", 1)[1]
                row[f"RN@{k}"] = metrics[metric_name] / value if value > 0 else 0.0
        plan_record = {
            "dataset": DATASET,
            "N": int(n_nodes),
            "budget": budget_name,
            "graph_seed": int(graph_seed),
            "planner": planner_name,
            "mapping": method_display_name(method_name),
            "supervision": "shared_bridge_anchors",
            "corpus_input": "full_vdb_component" if use_full_corpus else "none",
            "steps": step_records,
            "per_source_merge_error": per_source_error,
        }
        results.append(row)
        plans.append(plan_record)
        if on_planner_complete is not None:
            on_planner_complete(row, plan_record)
        del maps
    return results, plans


def _result_key(row):
    return (
        canonical_method_name(row["mapping"]),
        str(row["budget"]),
        int(row["N"]),
        int(row["graph_seed"]),
        str(row["planner"]),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=MULTIVDB_METHOD_NAMES,
        default=["ridge_map"],
        help="mapping methods; default: ridge_map",
    )
    parser.add_argument("--node-counts", nargs="+", type=int, default=list(DEFAULT_NODE_COUNTS))
    parser.add_argument("--budgets", nargs="+", choices=sorted(BUDGETS), default=list(BUDGETS))
    parser.add_argument("--graph-seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--planners", nargs="+", choices=PLANNER_NAMES, default=list(PLANNER_NAMES))
    parser.add_argument("--edge-factor", type=int, default=2)
    parser.add_argument("--shard-seed", type=int)
    parser.add_argument("--ks", nargs="+", type=int, default=[100])
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--search-backend", choices=["exact", "hnsw"], default="hnsw")
    parser.add_argument("--hnsw-m", type=int, default=64)
    parser.add_argument("--hnsw-ef-construction", type=int, default=200)
    parser.add_argument("--hnsw-ef-search", type=int, default=512)
    parser.add_argument("--faiss-threads", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("output/exp2"))
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if any(node_count < 2 for node_count in args.node_counts):
        raise ValueError("every node count must be at least two")
    if any(graph_seed < 0 for graph_seed in args.graph_seeds):
        raise ValueError("every --graph-seeds value must be non-negative")
    if args.shard_seed is not None and args.shard_seed < 0:
        raise ValueError("--shard-seed must be non-negative")
    if args.edge_factor <= 0:
        raise ValueError("--edge-factor must be positive")
    validate_retrieval_args(
        ks=args.ks,
        chunk_size=args.chunk_size,
        search_backend=args.search_backend,
        hnsw_m=args.hnsw_m,
        hnsw_ef_construction=args.hnsw_ef_construction,
        hnsw_ef_search=args.hnsw_ef_search,
        faiss_threads=args.faiss_threads,
    )
    validate_data()
    set_faiss_num_threads(args.faiss_threads)
    query_to_relevant, n_query_rows = build_eval_index()
    if n_query_rows != 300:
        raise ValueError(f"expected 300 SciFact test queries, found {n_query_rows}")

    output_dir = ensure_dir(args.output_dir)
    config = vars(args).copy()
    config["output_dir"] = str(output_dir)
    config.update({
        "dataset": DATASET,
        "target_model": TARGET_MODEL,
        "source_models": list(SOURCE_MODELS),
    })
    results_path = output_dir / "results.csv"
    plans_path = output_dir / "plans.json"
    if not args.resume:
        for path in (results_path, plans_path):
            path.unlink(missing_ok=True)
            path.with_name(path.name + ".tmp").unlink(missing_ok=True)
    prepare_run_config(
        output_dir / "config.json",
        config,
        resume=args.resume,
    )

    results = read_csv(results_path) if args.resume else []
    plans = read_json(plans_path, []) if args.resume else []
    result_keys = {_result_key(row) for row in results if not row.get("error")}
    plan_keys = {_result_key(plan) for plan in plans}
    completed = result_keys & plan_keys
    if args.resume and (completed != result_keys or completed != plan_keys):
        # A crash between the two atomic writes may leave one orphan record.
        # Keep only matched checkpoints; the missing planner is rerun below.
        results = [
            row
            for row in results
            if not row.get("error") and _result_key(row) in completed
        ]
        plans = [plan for plan in plans if _result_key(plan) in completed]
        write_csv(results_path, results)
        write_json(plans_path, plans)
    log_path = output_dir / "log.txt"
    with log_path.open("a" if args.resume else "w", encoding="utf8") as log:
        for budget_name in args.budgets:
            for n_nodes in args.node_counts:
                for graph_seed in args.graph_seeds:
                    for method_name in args.methods:
                        missing_planners = [
                            planner_name
                            for planner_name in args.planners
                            if (
                                method_name,
                                budget_name,
                                n_nodes,
                                graph_seed,
                                planner_name,
                            ) not in completed
                        ]
                        if not missing_planners:
                            continue
                        label = (
                            f"{method_display_name(method_name)} budget={budget_name} "
                            f"N={n_nodes} seed={graph_seed}"
                        )
                        print(f"== {label} ==", flush=True)
                        print(f"== {label} ==", file=log, flush=True)

                        def checkpoint(row, plan_record):
                            results.append(row)
                            plans.append(plan_record)
                            completed.add(_result_key(row))
                            write_csv(results_path, results)
                            write_json(plans_path, plans)
                            primary_k = max(args.ks)
                            recall_key = f"R@{primary_k}"
                            relative_ndcg_key = f"RN@{primary_k}"
                            message = (
                                f"{row['planner']}: {recall_key}={row[recall_key]:.4f} "
                                f"{relative_ndcg_key}={row[relative_ndcg_key]:.4f} "
                                f"merge_error={row['merge_error']:.4f}"
                            )
                            print(message, flush=True)
                            print(message, file=log, flush=True)

                        run_instance(
                            method_name=method_name,
                            n_nodes=n_nodes,
                            graph_seed=graph_seed,
                            budget_name=budget_name,
                            planners=missing_planners,
                            edge_factor=args.edge_factor,
                            shard_seed=args.shard_seed,
                            ks=args.ks,
                            chunk_size=args.chunk_size,
                            search_backend=args.search_backend,
                            hnsw_m=args.hnsw_m,
                            hnsw_ef_construction=args.hnsw_ef_construction,
                            hnsw_ef_search=args.hnsw_ef_search,
                            query_to_relevant=query_to_relevant,
                            on_planner_complete=checkpoint,
                        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
