"""Planner data structures and bridge-anchor builders."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Tuple

import numpy as np


@dataclass
class PlannerStep:
    child: str
    parent_set: List[str]
    primary_parent: str
    depth_child: int
    selected_by: str
    selection_diag: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)


def edge_key(u: str, v: str) -> Tuple[str, str]:
    return tuple(sorted((u, v)))


def frontier_edges(component: Iterable[str], adj: Dict[str, set]) -> List[Tuple[str, str]]:
    comp = set(component)
    out = []
    for u in sorted(comp):
        for v in sorted(adj[u]):
            if v not in comp:
                out.append((u, v))
    return sorted(out)


def rows_for_edge(graph: Dict, u: str, v: str, split: str = "train") -> np.ndarray:
    info = graph["edges"][edge_key(u, v)]
    return np.asarray(info.get(f"rows_{split}", info.get("rows_train", [])), dtype=np.int64)


def edge_support(graph: Dict, u: str, v: str) -> int:
    info = graph["edges"][edge_key(u, v)]
    return int(info.get("m_train", len(info.get("rows_train", []))))


def target_is_unit_normalised(target_embeddings: np.ndarray) -> bool:
    sample = np.asarray(target_embeddings[: min(len(target_embeddings), 4096)], dtype=np.float64)
    norms = np.linalg.norm(sample, axis=1)
    return abs(float(np.mean(norms)) - 1.0) < 1e-2 and float(np.std(norms)) < 1e-2


def construct_single_parent_bridge_anchors(*, parent: str, child: str,
                                            graph: Dict,
                                            embeddings_by_node: Dict[str, np.ndarray],
                                            maps: Dict[str, object],
                                            target_id: str):
    """Build bridge anchors for random/minhop/mst single-parent steps."""
    rows = rows_for_edge(graph, parent, child, "train")
    x_bridge = embeddings_by_node[child][rows]
    if parent == target_id:
        y_bridge = embeddings_by_node[target_id][rows].astype(np.float32, copy=True)
        true_target_rows = int(len(rows))
    else:
        y_bridge = maps[parent].transform(embeddings_by_node[parent][rows]).astype(np.float32, copy=True)
        true_target_rows = 0
    stats = {
        "num_parents": 1,
        "bridge_train_size": int(len(rows)),
        "unique_rows": int(len(rows)),
        "duplicate_rows": 0,
        "true_target_rows": int(true_target_rows),
        "pseudo_only_rows": int(len(rows) - true_target_rows),
        "max_single_edge_support": edge_support(graph, parent, child),
        "total_raw_anchor_rows": int(len(rows)),
        "support_unique_rows": int(len(rows)),
        "averaged_rows": 0,
        "renormalised_rows": 0,
    }
    return (np.ascontiguousarray(x_bridge, dtype=np.float32),
            np.ascontiguousarray(y_bridge, dtype=np.float32), stats)


def construct_component_bridge_anchors(*, parent_set: List[str], child: str,
                                       graph: Dict,
                                       embeddings_by_node: Dict[str, np.ndarray],
                                       maps: Dict[str, object],
                                       target_id: str,
                                       target_unit: bool = False,
                                       renorm_single_pseudo: bool = True):
    """Build node-to-component bridge anchors for Plan."""
    row_to_x: Dict[int, np.ndarray] = {}
    row_to_true: Dict[int, np.ndarray] = {}
    row_to_sum: Dict[int, np.ndarray] = {}
    row_to_n: Dict[int, int] = {}
    total_raw = 0
    max_single = 0

    for parent in sorted(parent_set):
        rows = rows_for_edge(graph, parent, child, "train")
        total_raw += int(len(rows))
        max_single = max(max_single, edge_support(graph, parent, child))
        child_x = embeddings_by_node[child][rows]
        if parent == target_id:
            y = embeddings_by_node[target_id][rows]
            for i, row in enumerate(rows):
                r = int(row)
                row_to_x.setdefault(r, child_x[i].astype(np.float32, copy=False))
                row_to_true[r] = y[i].astype(np.float32, copy=False)
        else:
            y = maps[parent].transform(embeddings_by_node[parent][rows]).astype(np.float32, copy=False)
            for i, row in enumerate(rows):
                r = int(row)
                row_to_x.setdefault(r, child_x[i].astype(np.float32, copy=False))
                if r not in row_to_sum:
                    row_to_sum[r] = y[i].astype(np.float32, copy=True)
                    row_to_n[r] = 1
                else:
                    row_to_sum[r] += y[i]
                    row_to_n[r] += 1

    x_rows = []
    y_rows = []
    true_rows = pseudo_rows = duplicate_rows = averaged_rows = renorm_rows = 0
    for row in sorted(row_to_x):
        x_rows.append(row_to_x[row])
        if row in row_to_true:
            y_rows.append(row_to_true[row])
            true_rows += 1
            if row in row_to_sum:
                duplicate_rows += 1
        else:
            n = row_to_n[row]
            avg = row_to_sum[row] / float(n)
            if n > 1:
                averaged_rows += 1
                duplicate_rows += 1
            if target_unit and (renorm_single_pseudo or n > 1):
                norm = float(np.linalg.norm(avg))
                if norm > 1e-12:
                    avg = avg / norm
                    renorm_rows += 1
            y_rows.append(avg.astype(np.float32, copy=False))
            pseudo_rows += 1

    if x_rows:
        x_bridge = np.stack(x_rows, axis=0).astype(np.float32, copy=False)
        y_bridge = np.stack(y_rows, axis=0).astype(np.float32, copy=False)
    else:
        x_bridge = np.zeros((0, embeddings_by_node[child].shape[1]), dtype=np.float32)
        y_bridge = np.zeros((0, embeddings_by_node[target_id].shape[1]), dtype=np.float32)

    stats = {
        "num_parents": int(len(parent_set)),
        "bridge_train_size": int(len(x_bridge)),
        "unique_rows": int(len(x_rows)),
        "duplicate_rows": int(duplicate_rows),
        "true_target_rows": int(true_rows),
        "pseudo_only_rows": int(pseudo_rows),
        "max_single_edge_support": int(max_single),
        "total_raw_anchor_rows": int(total_raw),
        "support_unique_rows": int(len(x_rows)),
        "averaged_rows": int(averaged_rows),
        "renormalised_rows": int(renorm_rows),
        "renorm_single_pseudo": bool(renorm_single_pseudo),
    }
    return (np.ascontiguousarray(x_bridge, dtype=np.float32),
            np.ascontiguousarray(y_bridge, dtype=np.float32), stats)
