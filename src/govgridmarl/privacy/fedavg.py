"""FedAvg aggregation of per-household model updates (task m7-t2).

Clients send the difference between their locally trained model and the global model
(a flat vector); the server averages the differences and applies the mean (McMahan et al.,
2017). With equal weights and one local step this is exactly distributed SGD; with several
local epochs it is FedAvg.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters


def fedavg(deltas: Sequence[torch.Tensor], weights: Sequence[float] | None = None) -> torch.Tensor:
    """Weighted mean of client update vectors (equal weights by default)."""
    if len(deltas) == 0:
        raise ValueError("fedavg needs at least one client update")
    stack = torch.stack(list(deltas))
    if weights is None:
        return stack.mean(dim=0)
    w = torch.as_tensor(list(weights), dtype=stack.dtype, device=stack.device)
    if w.numel() != stack.shape[0] or float(w.sum()) <= 0:
        raise ValueError("weights must match the number of clients and sum to a positive value")
    return (stack * (w / w.sum())[:, None]).sum(dim=0)


def get_flat(module: torch.nn.Module) -> torch.Tensor:
    """All parameters of ``module`` as one detached vector."""
    return parameters_to_vector(module.parameters()).detach().clone()


def apply_delta(module: torch.nn.Module, delta: torch.Tensor, lr: float = 1.0) -> None:
    """``theta <- theta + lr * delta`` in place."""
    with torch.no_grad():
        vector_to_parameters(
            parameters_to_vector(module.parameters()) + lr * delta, module.parameters()
        )


__all__ = ["fedavg", "get_flat", "apply_delta"]
