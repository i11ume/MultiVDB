"""Anchor-supervised hierarchical mixture-of-experts mapping.

The mapper keeps the reference H-MoE pipeline: a global MLP, hierarchical
source clustering, LoRA experts, and top-down tau-cascade routing.  Only the
rows selected by ``reference_indices`` provide supervision.
"""

from __future__ import annotations

import copy

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans

_TORCH_IMPORT_ERROR = None
try:
    import torch
    import torch.nn as nn
except (ImportError, OSError) as exc:  # optional until HMoE is instantiated
    torch = None
    nn = None
    _TORCH_IMPORT_ERROR = exc


def _require_torch() -> None:
    if torch is None or nn is None:
        detail = ""
        if _TORCH_IMPORT_ERROR is not None:
            message = str(_TORCH_IMPORT_ERROR).encode(
                "ascii", errors="backslashreplace"
            ).decode("ascii")
            detail = f" Import failed: {message}."
        raise RuntimeError(
            "H-MoE requires a working PyTorch installation in the active Python "
            f"environment.{detail} Select an interpreter where `import torch` succeeds."
        ) from None


_ModuleBase = nn.Module if nn is not None else object


class _LoRALayer(_ModuleBase):

    def __init__(self, in_features: int, out_features: int, rank: int = 8,
                 alpha: int = 16, dropout: float = 0.1):
        super().__init__()
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scaling * (self.dropout(x) @ self.lora_A @ self.lora_B)


class _LoRALinear(_ModuleBase):

    def __init__(self, base_linear: nn.Linear, rank: int, alpha: int, dropout: float):
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad = False
        self.lora_layer = _LoRALayer(
            base_linear.in_features, base_linear.out_features,
            rank=rank, alpha=alpha, dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_linear(x) + self.lora_layer(x)


class _MLP(_ModuleBase):

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 2048,
                 layer_num: int = 4, activation: str = "selu"):
        super().__init__()
        if layer_num == 1:
            layers = [nn.Linear(input_dim, output_dim)]
        else:
            layers = [nn.Linear(input_dim, hidden_dim)]
            layers += [nn.Linear(hidden_dim, hidden_dim) for _ in range(layer_num - 1)]
            layers.append(nn.Linear(hidden_dim, output_dim))
        self.layers = nn.ModuleList(layers)
        acts = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh,
                "leaky_relu": nn.LeakyReLU, "selu": nn.SELU}
        self.activation = acts[activation]()
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.activation(x)
        return x


class _TreeNode:
    def __init__(self, node_id: int, level: int, centroid: np.ndarray):
        self.node_id = node_id
        self.level = level
        self.centroid = centroid
        self.parent_id = None
        self.child_ids = []
        self.data_indices = None


def _wrap_lora(base_model: nn.Module, rank: int, alpha: int, dropout: float) -> nn.Module:
    model = copy.deepcopy(base_model)
    for p in model.parameters():
        p.requires_grad = False
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear):
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child_name, _LoRALinear(module, rank, alpha, dropout))
    return model


def _lora_parameters(model: nn.Module):
    return [p for p in model.parameters() if p.requires_grad]


class HMoE:
    name = "H-MoE"

    def __init__(self,
                 num_levels: int = 3,
                 branch_factor: int = 2,
                 hidden_dim: int = 2048,
                 layer_num: int = 4,
                 activation: str = "selu",
                 base_loss: str = "l1",
                 base_epochs: int = 120,
                 lora_epochs: int = 80,
                 lora_rank: int = 8,
                 lora_alpha: int = 16,
                 lora_dropout: float = 0.1,
                 alpha: float = 0.5,
                 beta: float = 0.0,
                 tau: float = 0.8,
                 local_nn_m: int = 100,
                 mse_weight: float = 1.0,
                 cosine_weight: float = 0.5,
                 base_lr: float = 1e-4,
                 base_weight_decay: float = 1e-5,
                 lora_lr: float = 1e-3,
                 base_batch_size: int = 4096,
                 batch_size: int = 1024,
                 train_internal_experts: bool = True,
                 min_expert_samples: int = 10,
                 device: str = None,
                 seed: int = 42):
        _require_torch()
        self.num_levels = int(num_levels)
        self.branch_factor = int(branch_factor)
        self.num_leaf_clusters = self.branch_factor ** (self.num_levels - 1)
        self.hidden_dim = hidden_dim
        self.layer_num = layer_num
        self.activation = activation
        self.base_loss = base_loss
        self.base_epochs = base_epochs
        self.lora_epochs = lora_epochs
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.tau = float(tau)
        self.local_nn_m = int(local_nn_m)
        self.mse_weight = float(mse_weight)
        self.cosine_weight = float(cosine_weight)
        self.base_lr = base_lr
        self.base_weight_decay = base_weight_decay
        self.lora_lr = lora_lr
        self.base_batch_size = int(base_batch_size)
        self.batch_size = int(batch_size)
        self.train_internal_experts = bool(train_internal_experts)
        self.min_expert_samples = int(min_expert_samples)
        self.seed = int(seed)
        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.base_model = None
        self.nodes = []
        self.root_id = None
        self.lora_adapters = {}
        self.input_dim = None
        self.output_dim = None
        self._u1 = None
        self._dir_scale = None

    def fit(self, source_ref, target_ref, reference_indices=None) -> "HMoE":
        source_ref = np.asarray(source_ref)
        target_ref = np.asarray(target_ref)
        if source_ref.ndim != 2 or target_ref.ndim != 2:
            raise ValueError("source and target anchors must be 2-D matrices")
        if len(source_ref) != len(target_ref) or len(source_ref) == 0:
            raise ValueError(
                "source and target anchors must have the same non-zero row count"
            )
        if source_ref.shape[1] == 0 or target_ref.shape[1] == 0:
            raise ValueError("source and target anchors must have non-zero dimensions")

        if reference_indices is not None:
            raw_ref = np.asarray(reference_indices).ravel()
            if len(raw_ref) == 0:
                raise ValueError("reference_indices must not be empty")
            if not np.issubdtype(raw_ref.dtype, np.integer):
                raise ValueError("reference_indices must contain integers")
            ref = raw_ref.astype(np.int64, copy=False)
            if np.any(ref < 0) or np.any(ref >= len(source_ref)):
                raise ValueError("reference_indices contain an out-of-range row")
            source_ref = source_ref[ref]
            target_ref = target_ref[ref]

        X = np.ascontiguousarray(source_ref, dtype=np.float32)
        Y = np.ascontiguousarray(target_ref, dtype=np.float32)
        if not np.isfinite(X).all() or not np.isfinite(Y).all():
            raise ValueError("source and target anchors must contain finite values")

        self.base_model = None
        self.nodes = []
        self.root_id = None
        self.lora_adapters = {}
        self._u1 = None
        self._dir_scale = None
        self.input_dim = X.shape[1]
        self.output_dim = Y.shape[1]

        torch.manual_seed(self.seed)
        if self.beta > 0:
            self._precompute_pca_direction(Y)

        self._build_tree(X)
        self._train_base(X, Y)
        self._train_lora_adapters(X, Y)
        return self

    def _base_criterion(self, pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        if self.base_loss == "l1":
            return nn.functional.l1_loss(pred, tgt)
        if self.base_loss == "mse":
            return nn.functional.mse_loss(pred, tgt)
        if self.base_loss == "cos":
            return 1 - nn.functional.cosine_similarity(pred, tgt, dim=1).mean()
        return (nn.functional.mse_loss(pred, tgt)
                + 0.5 * (1 - nn.functional.cosine_similarity(pred, tgt, dim=1).mean()))

    def _train_base(self, X: np.ndarray, Y: np.ndarray) -> None:
        n = len(X)
        model = _MLP(X.shape[1], Y.shape[1], self.hidden_dim,
                     self.layer_num, self.activation).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=self.base_lr,
                                weight_decay=self.base_weight_decay)
        Xt = torch.from_numpy(X)
        Yt = torch.from_numpy(Y)
        rng = np.random.default_rng(self.seed)
        model.train()
        for _ in range(self.base_epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.base_batch_size):
                idx = order[start:start + self.base_batch_size]
                xb = Xt[idx].to(self.device, non_blocking=True)
                yb = Yt[idx].to(self.device, non_blocking=True)
                opt.zero_grad()
                pred = model(xb)
                loss = self._base_criterion(pred, yb)
                if self.beta > 0 and self._u1 is not None:
                    loss = loss + self.beta * self._l_dir(pred, yb)
                loss.backward()
                opt.step()
        for p in model.parameters():
            p.requires_grad = False
        model.eval()
        self.base_model = model

    def _build_tree(self, X: np.ndarray) -> None:
        n = len(X)
        k = max(1, min(self.num_leaf_clusters, n))
        if k == 1:
            labels = np.zeros(n, dtype=np.int64)
            leaf_centroids = X.mean(axis=0, keepdims=True)
        else:
            mbk = MiniBatchKMeans(n_clusters=k, batch_size=min(1024, n),
                                  random_state=self.seed, n_init=3)
            labels = mbk.fit_predict(X)
            leaf_centroids = mbk.cluster_centers_

        self.nodes = []
        leaf_level = self.num_levels - 1
        level_nodes = [[] for _ in range(self.num_levels)]
        for leaf_id in range(k):
            node = _TreeNode(len(self.nodes), leaf_level, leaf_centroids[leaf_id].copy())
            node.data_indices = np.flatnonzero(labels == leaf_id).astype(np.int64)
            self.nodes.append(node)
            level_nodes[leaf_level].append(node.node_id)

        current = list(level_nodes[leaf_level])
        for level in range(self.num_levels - 2, -1, -1):
            num_children = len(current)
            num_parents = max(1, num_children // self.branch_factor)
            cents = np.stack([self.nodes[nid].centroid for nid in current], axis=0)
            if num_parents == 1:
                plabels = np.zeros(num_children, dtype=np.int64)
                pcents = [cents.mean(axis=0)]
            else:
                km = KMeans(n_clusters=num_parents, random_state=self.seed, n_init=10)
                plabels = km.fit_predict(cents)
                pcents = km.cluster_centers_
            parent_ids = []
            for p in range(num_parents):
                parent = _TreeNode(len(self.nodes), level, np.asarray(pcents[p]).copy())
                child_ids = [current[i] for i, lab in enumerate(plabels) if lab == p]
                rows = []
                for cid in child_ids:
                    self.nodes[cid].parent_id = parent.node_id
                    parent.child_ids.append(cid)
                    if len(self.nodes[cid].data_indices) > 0:
                        rows.append(self.nodes[cid].data_indices)
                parent.data_indices = (np.concatenate(rows) if rows
                                       else np.zeros(0, dtype=np.int64))
                self.nodes.append(parent)
                parent_ids.append(parent.node_id)
            level_nodes[level] = parent_ids
            current = parent_ids
        self.root_id = level_nodes[0][0]

    @staticmethod
    def _l_local(outputs: torch.Tensor, targets: torch.Tensor,
                  src_batch: torch.Tensor, m: int = 100) -> torch.Tensor:
        """Preserve target distances to within-batch source neighbours."""
        B = src_batch.shape[0]
        if B < 2:
            return torch.tensor(0.0, device=outputs.device)
        k = min(m, B - 1)
        with torch.no_grad():
            src_dist = torch.cdist(src_batch, src_batch)
            diag = torch.eye(B, device=src_dist.device, dtype=torch.bool)
            src_dist = src_dist.masked_fill(diag, float("inf"))
            _, nn_idx = torch.topk(src_dist, k=k, dim=1, largest=False)
        f_pair = (outputs.unsqueeze(1) - outputs[nn_idx]).norm(dim=-1)
        y_pair = (targets.unsqueeze(1) - targets[nn_idx]).norm(dim=-1)
        return (f_pair - y_pair).abs().mean()

    def _precompute_pca_direction(self, Y: np.ndarray, max_samples: int = 50_000) -> None:
        Yc = Y[:max_samples] - Y[:max_samples].mean(axis=0, keepdims=True)
        self._dir_scale = float((Yc ** 2).sum(axis=1).mean()) + 1e-8
        _, _, Vt = np.linalg.svd(Yc, full_matrices=False)
        u1 = Vt[0].astype(np.float32)
        u1 = u1 / (np.linalg.norm(u1) + 1e-12)
        if u1[np.argmax(np.abs(u1))] < 0:
            u1 = -u1
        self._u1 = torch.from_numpy(u1)

    def _l_dir(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        u = self._u1.to(outputs.device)
        e = outputs - targets
        e_sq = e.pow(2).sum(dim=1)
        proj_sq = (e @ u).pow(2)
        off = (e_sq - proj_sq).clamp_min(0.0)
        return (off / self._dir_scale).mean()

    def _train_lora_adapters(self, X: np.ndarray, Y: np.ndarray) -> None:
        leaf_level = self.num_levels - 1
        if self.train_internal_experts:
            train_nodes = [nd for nd in self.nodes
                           if nd.data_indices is not None
                           and len(nd.data_indices) >= self.min_expert_samples]
        else:
            train_nodes = [nd for nd in self.nodes if nd.level == leaf_level
                           and len(nd.data_indices) >= self.min_expert_samples]

        Xt = torch.from_numpy(X)
        Yt = torch.from_numpy(Y)
        rng = np.random.default_rng(self.seed + 1)
        for node in train_nodes:
            rows = node.data_indices
            n = len(rows)
            bs = min(self.batch_size, n)
            expert = _wrap_lora(self.base_model, self.lora_rank,
                                self.lora_alpha, self.lora_dropout).to(self.device)
            opt = torch.optim.Adam(_lora_parameters(expert), lr=self.lora_lr)
            expert.train()
            for _ in range(self.lora_epochs):
                order = rows[rng.permutation(n)]
                for start in range(0, n, bs):
                    idx = order[start:start + bs]
                    xb = Xt[idx].to(self.device, non_blocking=True)
                    yb = Yt[idx].to(self.device, non_blocking=True)
                    opt.zero_grad()
                    out = expert(xb)
                    loss = self.cosine_weight * (
                        1 - nn.functional.cosine_similarity(out, yb, dim=1).mean())
                    if self.mse_weight > 0:
                        loss = loss + self.mse_weight * nn.functional.mse_loss(out, yb)
                    if self.alpha > 0:
                        loss = loss + self.alpha * self._l_local(
                            out, yb, xb, m=self.local_nn_m)
                    if self.beta > 0 and self._u1 is not None:
                        loss = loss + self.beta * self._l_dir(out, yb)
                    loss.backward()
                    opt.step()
            expert.eval()
            self.lora_adapters[node.node_id] = expert

    def _route_single(self, x: np.ndarray) -> int:
        """Route one vector through the tau cascade."""
        node_id = self.root_id
        while True:
            node = self.nodes[node_id]
            if not node.child_ids:
                return node_id
            cents = np.stack([self.nodes[c].centroid for c in node.child_ids], axis=0)
            d = np.linalg.norm(cents - x[None, :], axis=1)
            order = np.argsort(d)
            d_min = float(d[order[0]])
            d_next = float(d[order[1]]) if len(d) > 1 else d_min
            rho = (d_min / d_next) if d_next > 0 else 0.0
            if d_next > 0 and rho > self.tau:
                return node_id
            node_id = node.child_ids[int(order[0])]

    def get_expert_assignments(self, embeddings: np.ndarray) -> np.ndarray:
        out = np.empty(len(embeddings), dtype=np.int64)
        for i in range(len(embeddings)):
            out[i] = self._route_single(embeddings[i])
        return out

    def transform(self, source_d1, target_d1=None) -> np.ndarray:
        if self.base_model is None:
            raise RuntimeError("H-MoE must be fit before transform")
        source = np.asarray(source_d1)
        if source.ndim != 2:
            raise ValueError("source vectors must be a 2-D matrix")
        if source.shape[1] != self.input_dim:
            raise ValueError(
                f"source vectors have dimension {source.shape[1]}; "
                f"expected {self.input_dim}"
            )
        X = np.ascontiguousarray(source, dtype=np.float32)
        if not np.isfinite(X).all():
            raise ValueError("source vectors must contain finite values")
        results = np.zeros((len(X), self.output_dim), dtype=np.float32)
        expert_ids = self.get_expert_assignments(X)
        infer_bs = self.batch_size * 4
        with torch.no_grad():
            for expert_id in np.unique(expert_ids):
                mask = expert_ids == expert_id
                model = self.lora_adapters.get(int(expert_id), self.base_model)
                rows = np.flatnonzero(mask)
                for start in range(0, len(rows), infer_bs):
                    idx = rows[start:start + infer_bs]
                    xb = torch.from_numpy(X[idx]).to(self.device)
                    results[idx] = model(xb).cpu().numpy()
        return np.ascontiguousarray(results, dtype=np.float32)
