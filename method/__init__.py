from __future__ import annotations

from importlib import import_module
from inspect import signature

from .RidgeMap import RidgeMap


_SPECS = {
    "cca": ("CCA", "CCAMapping", "CCA"),
    "gw": ("GW", "GromovWassersteinMapping", "GW"),
    "hmoe": ("HMoE", "HMoE", "HMoE"),
    "la2m": ("LA2M", "LA2M", "LA2M"),
    "mlp": ("MLP", "MLPMapping", "MLP"),
    "ridge_map": ("RidgeMap", "RidgeMap", "RidgeMap"),
}
_ALIASES = {
    "h-moe": "hmoe",
    "nonlinear": "mlp",
    "nonlinearmapping": "mlp",
    "ridge": "ridge_map",
    "ridgemap": "ridge_map",
}

METHOD_NAMES = tuple(_SPECS)
PAIRWISE_METHOD_NAMES = METHOD_NAMES
MULTIVDB_METHOD_NAMES = ("la2m", "ridge_map")


def canonical_method_name(name: str) -> str:
    key = str(name).strip().lower().replace(" ", "_")
    key = _ALIASES.get(key, key)
    if key not in _SPECS:
        raise ValueError(f"unknown method {name!r}; choose from {', '.join(METHOD_NAMES)}")
    return key


def method_display_name(name: str) -> str:
    return _SPECS[canonical_method_name(name)][2]


def create_method(name: str, *, seed: int = 42, **kwargs):
    key = canonical_method_name(name)
    module_name, class_name, _ = _SPECS[key]
    cls = getattr(import_module(f".{module_name}", __name__), class_name)
    parameters = signature(cls).parameters
    if "random_state" in parameters:
        kwargs.setdefault("random_state", seed)
    if "seed" in parameters:
        kwargs.setdefault("seed", seed)
    return cls(**kwargs)


def fit_metadata(mapper) -> dict:
    alpha = getattr(mapper, "best_alpha", None)
    return {"selected_alpha": float(alpha)} if alpha is not None else {}


def __getattr__(name: str):
    if name == "RidgeMap":
        return RidgeMap
    exports = {class_name: key for key, (_, class_name, _) in _SPECS.items()}
    exports["NonLinearMapping"] = "mlp"
    if name not in exports:
        raise AttributeError(name)
    key = exports[name]
    module_name, class_name, _ = _SPECS[key]
    cls = getattr(import_module(f".{module_name}", __name__), class_name)
    return cls


__all__ = [
    "METHOD_NAMES",
    "PAIRWISE_METHOD_NAMES",
    "MULTIVDB_METHOD_NAMES",
    "canonical_method_name",
    "method_display_name",
    "create_method",
    "fit_metadata",
    "RidgeMap",
]
