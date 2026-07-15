"""Node-to-component support planner."""

from __future__ import annotations

from collections import deque

import numpy as np

from .base import PlannerStep, edge_support, rows_for_edge


def _hop_distances(adj, target_id):
    dist = {target_id: 0}
    q = deque([target_id])
    while q:
        u = q.popleft()
        for v in sorted(adj[u]):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def _support(graph, parents, child):
    rows = []
    max_single = 0
    total = 0
    for parent in parents:
        r = rows_for_edge(graph, parent, child, "train")
        rows.extend(int(x) for x in r)
        total += int(len(r))
        max_single = max(max_single, edge_support(graph, parent, child))
    return len(set(rows)), max_single, total


def build_plan(*, node_ids, target_id, graph, seed: int = 0, log=print):
    rng = np.random.default_rng(seed * 7919 + 23)
    adj = graph["adj"]
    hop = _hop_distances(adj, target_id)
    component = {target_id}
    depth = {target_id: 0}
    steps = []
    while len(component) < len(node_ids):
        scored = []
        for child in sorted(v for v in node_ids if v not in component):
            parents = sorted(u for u in adj[child] if u in component)
            if not parents:
                continue
            support, max_single, total_raw = _support(graph, parents, child)
            prospective_depth = 1 + min(depth[u] for u in parents)
            scored.append((support, -prospective_depth, -hop.get(child, 10**9),
                           max_single, child, parents, total_raw))
        if not scored:
            log("[warn] plan planner stopped: no reachable child")
            break
        best_key = max(x[:4] for x in scored)
        tied = [x for x in scored if x[:4] == best_key]
        chosen = tied[int(rng.integers(0, len(tied)))] if len(tied) > 1 else tied[0]
        support, neg_depth, neg_hop, max_single, child, parents, total_raw = chosen
        min_parent_depth = min(depth[u] for u in parents)
        best_parents = [u for u in parents if depth[u] == min_parent_depth]
        best_m = max(edge_support(graph, u, child) for u in best_parents)
        best_parents = [u for u in best_parents if edge_support(graph, u, child) == best_m]
        parent = best_parents[int(rng.integers(0, len(best_parents)))] if len(best_parents) > 1 else best_parents[0]
        d = depth[parent] + 1
        steps.append(PlannerStep(
            child=child,
            parent_set=parents,
            primary_parent=parent,
            depth_child=int(d),
            selected_by="node_to_component_support",
            selection_diag={
                "support_unique_rows": int(support),
                "max_single_edge_support": int(max_single),
                "total_raw_anchor_rows": int(total_raw),
                "candidate_count": int(len(scored)),
                "parents_in_component": int(len(parents)),
                "child_hop_to_target": int(hop.get(child, -1)),
                "tie_break": "support_then_depth_then_hop_then_max_single_then_random",
            },
        ))
        component.add(child)
        depth[child] = d
    return steps
