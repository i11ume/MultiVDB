"""Minimum-hop single-parent planner."""

from __future__ import annotations

from collections import deque

import numpy as np

from .base import PlannerStep, edge_support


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


def build_plan(*, node_ids, target_id, graph, seed: int = 0, log=print):
    rng = np.random.default_rng(seed * 7919 + 17)
    adj = graph["adj"]
    d0 = _hop_distances(adj, target_id)
    component = {target_id}
    depth = {target_id: 0}
    steps = []
    while len(component) < len(node_ids):
        children = sorted(v for v in node_ids if v not in component and any(u in component for u in adj[v]))
        if not children:
            log("[warn] minhop planner stopped: no reachable child")
            break
        min_hop = min(d0.get(v, 10**9) for v in children)
        children = [v for v in children if d0.get(v, 10**9) == min_hop]
        scored = []
        for child in children:
            parents = sorted(u for u in adj[child] if u in component)
            min_depth = min(depth[u] for u in parents)
            parents_at = [u for u in parents if depth[u] == min_depth]
            max_m = max(edge_support(graph, u, child) for u in parents_at)
            top = [u for u in parents_at if edge_support(graph, u, child) == max_m]
            scored.append(((min_depth, -max_m), child, top, parents, max_m))
        best_key = min(x[0] for x in scored)
        tied_children = [x for x in scored if x[0] == best_key]
        chosen = tied_children[int(rng.integers(0, len(tied_children)))] if len(tied_children) > 1 else tied_children[0]
        _, child, top_parents, parents, max_m = chosen
        parent = top_parents[int(rng.integers(0, len(top_parents)))] if len(top_parents) > 1 else top_parents[0]
        d = depth[parent] + 1
        steps.append(PlannerStep(
            child=child,
            parent_set=[parent],
            primary_parent=parent,
            depth_child=int(d),
            selected_by="minhop",
            selection_diag={
                "child_hop_to_target": int(min_hop),
                "candidate_children": int(len(children)),
                "parents_in_component": int(len(parents)),
                "parent_max_m_train": int(max_m),
                "tie_break": "min_hop_then_parent_depth_then_max_m_then_random",
            },
        ))
        component.add(child)
        depth[child] = d
    return steps
