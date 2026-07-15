"""Merge planners for Multi-VDB experiments."""

from .base import (PlannerStep, construct_component_bridge_anchors,
                   construct_single_parent_bridge_anchors)

PLANNER_NAMES = ("random", "minhop", "mst", "plan")


def get_planner(name: str):
    key = name.strip().lower()
    if key == "random":
        from .random import build_plan
    elif key == "minhop":
        from .minhop import build_plan
    elif key == "mst":
        from .mst import build_plan
    elif key == "plan":
        from .plan import build_plan
    else:
        raise KeyError(f"Unknown planner {name!r}. Available: {PLANNER_NAMES}")
    return build_plan


__all__ = [
    "PlannerStep", "construct_component_bridge_anchors",
    "construct_single_parent_bridge_anchors", "get_planner", "PLANNER_NAMES",
]
