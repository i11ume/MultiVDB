#!/usr/bin/env python3
"""Exp1: SciFact pairwise integration."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exp.common import (DATASET, PAIRWISE_MODEL_PAIRS, ensure_dir,
                        filter_qrels_to_rows, read_csv,
                        prepare_run_config, split_pairwise_anchors, transform_in_chunks,
                        transform_rows_into, validate_retrieval_args, write_csv)
from method import (PAIRWISE_METHOD_NAMES, canonical_method_name, create_method,
                    fit_metadata, method_display_name)
from utils.beir_data import build_eval_index
from utils.data_loader import load_corpus, load_queries, validate_data
from utils.retrieval import (get_faiss_num_threads, merge_error,
                             rank_metrics_at_ks, set_faiss_num_threads)


DEFAULT_TRAIN_FRACTIONS = (0.005, 0.01, 0.05)


def _parse_pair(value: str):
    normalised = value.strip().lower().replace("->", "-")
    if "-" not in normalised:
        raise argparse.ArgumentTypeError("model pairs must look like gemini-openai")
    source, target = normalised.split("-", 1)
    pair = (source, target)
    if pair not in PAIRWISE_MODEL_PAIRS:
        allowed = ", ".join(f"{a}-{b}" for a, b in PAIRWISE_MODEL_PAIRS)
        raise argparse.ArgumentTypeError(f"unsupported paper pair {value!r}; choose from {allowed}")
    return pair


def _result_key(row):
    return (
        canonical_method_name(row["method"]),
        str(row["source_model"]),
        str(row["target_model"]),
        f"{float(row['train_fraction']):.12g}",
    )


def run_pair(
    *,
    method_name: str,
    source_model: str,
    target_model: str,
    train_fraction: float,
    seed: int,
    test_anchors: int,
    ks,
    chunk_size: int,
    search_backend: str,
    hnsw_m: int,
    hnsw_ef_construction: int,
    hnsw_ef_search: int,
    query_to_relevant,
):
    source_corpus = load_corpus(source_model)
    target_corpus = load_corpus(target_model)
    target_queries = load_queries(target_model)
    if len(source_corpus) != len(target_corpus):
        raise ValueError("source and target corpora are not row-aligned")

    train_rows, test_rows = split_pairwise_anchors(
        len(source_corpus), train_fraction, seed, test_size=test_anchors
    )
    mapper = create_method(method_name, seed=seed)
    started = time.perf_counter()
    mapper.fit(source_corpus, target_corpus, reference_indices=train_rows)
    fit_seconds = time.perf_counter() - started

    test_predictions, test_transform_seconds = transform_in_chunks(
        mapper, source_corpus[test_rows], chunk_size=chunk_size
    )
    error = merge_error(test_predictions, target_corpus[test_rows])

    native_rows = np.concatenate((train_rows, test_rows))
    native_mask = np.zeros(len(source_corpus), dtype=bool)
    native_mask[native_rows] = True
    mapped_rows = np.flatnonzero(~native_mask)
    integrated = np.empty(target_corpus.shape, dtype=np.float32)
    integrated[native_rows] = target_corpus[native_rows]
    corpus_transform_seconds = transform_rows_into(
        mapper,
        source_corpus,
        mapped_rows,
        integrated,
        chunk_size=chunk_size,
    )

    qrels = filter_qrels_to_rows(
        query_to_relevant,
        n_docs=len(integrated),
        n_queries=len(target_queries),
    )
    metrics = rank_metrics_at_ks(
        target_queries,
        integrated,
        qrels,
        list(ks),
        metric="cosine",
        search_backend=search_backend,
        hnsw_m=hnsw_m,
        hnsw_ef_construction=hnsw_ef_construction,
        hnsw_ef_search=hnsw_ef_search,
    )
    row = {
        "dataset": DATASET,
        "method": method_display_name(method_name),
        "supervision": "shared_anchors",
        "corpus_input": (
            "full_source_and_target"
            if canonical_method_name(method_name) == "la2m" else "none"
        ),
        "source_model": source_model,
        "target_model": target_model,
        "train_fraction": float(train_fraction),
        "anchor_count": int(len(train_rows)),
        "test_anchor_count": int(len(test_rows)),
        "mapped_rows": int(len(mapped_rows)),
        "merge_error": error,
        "fit_seconds": fit_seconds,
        "transform_seconds": test_transform_seconds + corpus_transform_seconds,
        "n_queries": int(len(qrels)),
        "search_backend": search_backend,
        "hnsw_m": hnsw_m if search_backend == "hnsw" else "",
        "hnsw_ef_construction": hnsw_ef_construction if search_backend == "hnsw" else "",
        "hnsw_ef_search": hnsw_ef_search if search_backend == "hnsw" else "",
        "seed": int(seed),
    }
    row.update(fit_metadata(mapper))
    row.update(metrics)
    return row


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=PAIRWISE_METHOD_NAMES,
        default=["ridge_map"],
        help="mapping methods; default: ridge_map",
    )
    parser.add_argument(
        "--pairs",
        nargs="+",
        type=_parse_pair,
        default=list(PAIRWISE_MODEL_PAIRS),
        metavar="SOURCE-TARGET",
        help="paper model pairs; default: all six",
    )
    parser.add_argument(
        "--train-fractions",
        nargs="+",
        type=float,
        default=list(DEFAULT_TRAIN_FRACTIONS),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-anchors", type=int, default=1024)
    parser.add_argument("--ks", nargs="+", type=int, default=[10])
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--search-backend", choices=["exact", "hnsw"], default="hnsw")
    parser.add_argument("--hnsw-m", type=int, default=64)
    parser.add_argument("--hnsw-ef-construction", type=int, default=200)
    parser.add_argument("--hnsw-ef-search", type=int, default=512)
    parser.add_argument("--faiss-threads", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("output/exp1"))
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.seed < 0:
        raise ValueError("--seed must be non-negative")
    if args.test_anchors <= 0:
        raise ValueError("--test-anchors must be positive")
    if any(not 0.0 < fraction < 1.0 for fraction in args.train_fractions):
        raise ValueError("every --train-fractions value must be between zero and one")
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
    config["pairs"] = [f"{source}-{target}" for source, target in args.pairs]
    config["output_dir"] = str(output_dir)
    config["dataset"] = DATASET
    results_path = output_dir / "results.csv"
    if not args.resume:
        results_path.unlink(missing_ok=True)
        results_path.with_name(results_path.name + ".tmp").unlink(missing_ok=True)
    prepare_run_config(
        output_dir / "config.json",
        config,
        resume=args.resume,
    )

    results = read_csv(results_path) if args.resume else []
    completed = {_result_key(row) for row in results if not row.get("error")}
    log_path = output_dir / "log.txt"
    with log_path.open("a" if args.resume else "w", encoding="utf8") as log:
        if args.faiss_threads:
            message = f"FAISS threads: {get_faiss_num_threads()}"
            print(message)
            print(message, file=log, flush=True)
        for method_name in args.methods:
            for train_fraction in args.train_fractions:
                for source_model, target_model in args.pairs:
                    key = (
                        method_name,
                        source_model,
                        target_model,
                        f"{float(train_fraction):.12g}",
                    )
                    if key in completed:
                        continue
                    label = (
                        f"{method_display_name(method_name)} "
                        f"{source_model}->{target_model} phi={train_fraction:g}"
                    )
                    print(f"== {label} ==", flush=True)
                    print(f"== {label} ==", file=log, flush=True)
                    row = run_pair(
                        method_name=method_name,
                        source_model=source_model,
                        target_model=target_model,
                        train_fraction=train_fraction,
                        seed=args.seed,
                        test_anchors=args.test_anchors,
                        ks=args.ks,
                        chunk_size=args.chunk_size,
                        search_backend=args.search_backend,
                        hnsw_m=args.hnsw_m,
                        hnsw_ef_construction=args.hnsw_ef_construction,
                        hnsw_ef_search=args.hnsw_ef_search,
                        query_to_relevant=query_to_relevant,
                    )
                    results.append(row)
                    completed.add(_result_key(row))
                    write_csv(results_path, results)
                    primary_k = 10 if 10 in args.ks else max(args.ks)
                    recall_key = f"R@{primary_k}"
                    ndcg_key = f"nDCG@{primary_k}"
                    prefix = (
                        f"alpha={row['selected_alpha']:g} "
                        if "selected_alpha" in row else ""
                    )
                    message = (
                        f"{prefix}{recall_key}={row[recall_key]:.4f} "
                        f"{ndcg_key}={row[ndcg_key]:.4f} "
                        f"merge_error={row['merge_error']:.4f}"
                    )
                    print(message, flush=True)
                    print(message, file=log, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
