"""Random frontier planner."""

from __future__ import annotations

import numpy as np

from .base import PlannerStep, frontier_edges


def build_plan(*, node_ids, target_id, graph, seed: int = 0, log=print):
    rng = np.random.default_rng(seed * 7919 + 11)
    adj = graph["adj"]
    component = {target_id}
    depth = {target_id: 0}
    steps = []
    while len(component) < len(node_ids):
        candidates = frontier_edges(component, adj)
        if not candidates:
            log("[warn] random planner stopped: no frontier edge")
            break
        idx = int(rng.integers(0, len(candidates)))
        parent, child = candidates[idx]
        d = depth[parent] + 1
        steps.append(PlannerStep(
            child=child,
            parent_set=[parent],
            primary_parent=parent,
            depth_child=int(d),
            selected_by="random_frontier",
            selection_diag={"frontier_size": int(len(candidates)), "tie_break": "uniform_random"},
        ))
        component.add(child)
        depth[child] = d
    return steps
