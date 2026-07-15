"""Maximum-spanning-tree single-parent planner."""

from __future__ import annotations

from collections import deque

from .base import PlannerStep, edge_support


class _DSU:
    def __init__(self, nodes):
        self.parent = {x: x for x in nodes}
        self.rank = {x: 0 for x in nodes}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def build_plan(*, node_ids, target_id, graph, seed: int = 0, log=print):
    edges = []
    seen = set()
    for u in node_ids:
        for v in graph["adj"][u]:
            key = tuple(sorted((u, v)))
            if key in seen:
                continue
            seen.add(key)
            edges.append((-edge_support(graph, u, v), key[0], key[1]))
    edges.sort()

    dsu = _DSU(node_ids)
    tree_adj = {n: set() for n in node_ids}
    picked = []
    for neg_w, u, v in edges:
        if dsu.union(u, v):
            tree_adj[u].add(v)
            tree_adj[v].add(u)
            picked.append((u, v, -neg_w))
        if len(picked) == len(node_ids) - 1:
            break
    if len(picked) != len(node_ids) - 1:
        log("[warn] mst planner built a forest; graph may be disconnected")

    depth = {target_id: 0}
    parent = {}
    q = deque([target_id])
    order = []
    while q:
        u = q.popleft()
        for v in sorted(tree_adj[u]):
            if v in depth:
                continue
            depth[v] = depth[u] + 1
            parent[v] = u
            order.append(v)
            q.append(v)

    steps = []
    for child in order:
        par = parent[child]
        steps.append(PlannerStep(
            child=child,
            parent_set=[par],
            primary_parent=par,
            depth_child=int(depth[child]),
            selected_by="maximum_spanning_tree",
            selection_diag={
                "tree_edge_m_train": int(edge_support(graph, par, child)),
                "tree_edges": int(len(picked)),
            },
        ))
    return steps
