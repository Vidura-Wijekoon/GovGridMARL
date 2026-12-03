"""Differential privacy: Gaussian mechanism, clipping and accounting (tasks m7-t4 .. m7-t6).

Privacy unit
------------
The protected record is one **household-day**: the trajectory (observations, actions,
rewards) of one household cluster over one simulated day. In the federated learner every
client holds, per round, a fresh batch of household-days; the local DP-SGD step clips the
gradient of *each household-day* to norm ``C``, sums, adds ``N(0, sigma^2 C^2 I)`` and
averages (Abadi et al., 2016). A household-day takes part in the ``K`` local steps of one
round only (the next round uses new days), so its privacy loss is the composition of ``K``
full-batch Gaussian mechanisms - the quantity :func:`epsilon_for` returns and the Phase-3
target (epsilon <= 1.0) is checked against.

A household that contributes a day in every round accumulates loss across rounds; that
cumulative figure is tracked by :class:`GaussianRDPAccountant` and reported next to the
per-day figure, never instead of it.

Accounting
----------
Renyi DP of the Gaussian mechanism with sensitivity ``C`` and noise ``sigma C`` at order
``alpha`` is ``alpha / (2 sigma^2)`` (Mironov, 2017); it adds over steps. Conversion to
(epsilon, delta) uses the bound of Balle et al. (2020), the same one Opacus' RDP accountant
uses, so the numbers can be cross-checked against ``opacus.accountants.RDPAccountant`` with
``sample_rate = 1`` (see ``tests/test_privacy.py``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

DEFAULT_ORDERS: tuple[float, ...] = tuple(
    [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 256))
)


def rdp_to_epsilon(rdp: Sequence[float], orders: Sequence[float], delta: float) -> float:
    """Tightest epsilon over the orders (Balle et al., 2020, Theorem 21 form used by Opacus)."""
    r, a = np.asarray(rdp, dtype=float), np.asarray(orders, dtype=float)
    eps = r - (np.log(delta) + np.log(a)) / (a - 1) + np.log((a - 1) / a)
    eps = eps[np.isfinite(eps)]
    return float(max(0.0, eps.min())) if eps.size else float("inf")


def epsilon_for(
    noise_multiplier: float, steps: int, delta: float = 1e-5, orders=DEFAULT_ORDERS
) -> float:
    """Epsilon of ``steps`` full-batch Gaussian mechanisms with the given noise multiplier."""
    if noise_multiplier <= 0:
        return float("inf")
    a = np.asarray(orders, dtype=float)
    return rdp_to_epsilon(steps * a / (2.0 * noise_multiplier**2), a, delta)


def noise_for_epsilon(
    target_epsilon: float, steps: int, delta: float = 1e-5, tol: float = 1e-4
) -> float:
    """Smallest noise multiplier whose ``steps``-fold composition meets ``target_epsilon`` (m7-t6)."""
    if not math.isfinite(target_epsilon):
        return 0.0
    lo, hi = 1e-2, 1e4
    while hi / lo > 1 + tol:
        mid = math.sqrt(lo * hi)
        if epsilon_for(mid, steps, delta) > target_epsilon:
            lo = mid
        else:
            hi = mid
    return hi


class GaussianRDPAccountant:
    """Tracks the cumulative privacy loss of a sequence of Gaussian-mechanism steps (m7-t5)."""

    def __init__(self, delta: float = 1e-5, orders: Sequence[float] = DEFAULT_ORDERS) -> None:
        self.delta = float(delta)
        self.orders = np.asarray(orders, dtype=float)
        self.rdp = np.zeros_like(self.orders)
        self.steps = 0
        self.history: list[tuple[int, float]] = []

    def step(self, noise_multiplier: float, n_steps: int = 1) -> float:
        """Account for ``n_steps`` mechanisms; returns the cumulative epsilon."""
        if noise_multiplier <= 0:
            self.rdp = np.full_like(self.orders, np.inf)
        else:
            self.rdp = self.rdp + n_steps * self.orders / (2.0 * noise_multiplier**2)
        self.steps += int(n_steps)
        eps = self.epsilon()
        self.history.append((self.steps, eps))
        return eps

    def epsilon(self) -> float:
        if self.steps == 0:
            return 0.0
        return rdp_to_epsilon(self.rdp, self.orders, self.delta)

    def state_dict(self) -> dict:
        return {"delta": self.delta, "rdp": self.rdp.tolist(), "steps": self.steps}

    def load_state_dict(self, d: dict) -> None:
        self.rdp = np.asarray(d.get("rdp", self.rdp), dtype=float)
        self.steps = int(d.get("steps", self.steps))


# Backwards-compatible name used by the Month-1 skeleton.
PrivacyAccountant = GaussianRDPAccountant


def clip_factors(norms, max_grad_norm: float):
    """Per-record scale ``min(1, C / ||g||)`` (works on numpy arrays and torch tensors)."""
    return (max_grad_norm / (norms + 1e-12)).clip(max=1.0)


__all__ = [
    "DEFAULT_ORDERS",
    "rdp_to_epsilon",
    "epsilon_for",
    "noise_for_epsilon",
    "GaussianRDPAccountant",
    "PrivacyAccountant",
    "clip_factors",
]
