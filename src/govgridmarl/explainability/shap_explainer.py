"""Shapley attribution of curtailment decisions (tasks m8-t1 .. m8-t4).

What is explained (m8-t2)
-------------------------
One decision = one household cluster, one hour: the actor maps the household's observation
(and its identity) to a distribution over the curtailment levels. The explainer attributes
the **action probabilities** to feature groups; every other target used in the thesis is a
linear function of them, so one computation serves all:

* ``expected curtailment``  sum_k p_k * k / (n_levels - 1)   - "how much is curtailed"
* ``chosen action``         p_a for the action that was taken - "why this level"
* ``any curtailment``       1 - p_0                           - "why curtail at all"

Features are grouped into the quantities a person would name (time of day is sin + cos, the
income group is a one-hot, the household identity is the id one-hot of the shared network).
An action mask (the comfort shield) is treated as context of the decision, not as a feature:
it is applied to every model evaluation and reported next to the explanation.

How (m8-t1)
-----------
Interventional Shapley values with a background sample: a coalition ``S`` keeps the groups
in ``S`` at their actual values and fills the others from each background row; ``v(S)`` is
the mean policy output. With 15 groups all ``2^15`` coalitions are enumerated, so the
values are **exact** for the chosen background (no sampling error); the ``shap`` library's
exact and kernel explainers are used as an independent cross-check and as the cheaper
approximation (``experiments/explain_policy.py``, ``tests/test_explainability.py``).

Because the whole coalition table is available, fidelity is measured directly on the policy
rather than on a surrogate (m8-t4): keep only the ``k`` top-ranked groups and check whether
the policy still takes the same action (:func:`sufficiency`), or remove them and check that
it does not (:func:`deletion`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from math import factorial

import numpy as np
import torch

BASE_FEATURES: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("time of day", (0, 1)),
    ("own inflexible load", (2,)),
    ("own flexible load", (3,)),
    ("own load forecast (next hour)", (4,)),
    ("price now", (5,)),
    ("price next hour", (6,)),
    ("solar availability", (7,)),
    ("bus voltage", (8,)),
    ("max line loading", (9,)),
    ("aggregate residential load", (10,)),
    ("own curtailment burden", (11,)),
    ("burden vs population mean", (12,)),
    ("previous action", (13,)),
)
IDENTITY = "household identity"


def feature_groups(obs_dim: int) -> list[tuple[str, tuple[int, ...]]]:
    """Named observation groups for an observation of ``14 + n_groups`` entries."""
    if obs_dim < 15:
        raise ValueError("observation layout not recognised (expected 14 + n_groups entries)")
    return [*BASE_FEATURES, ("income group", tuple(range(14, obs_dim)))]


@lru_cache(maxsize=8)
def shapley_matrix(n: int) -> np.ndarray:
    """``W`` (n, 2^n) with ``phi = W @ v`` for a coalition table ``v`` indexed by bitmask."""
    idx = np.arange(2**n)
    size = np.zeros(2**n, dtype=int)
    for g in range(n):
        size += (idx >> g) & 1
    f = np.array([factorial(k) for k in range(n + 1)], dtype=float)
    w_in = f[np.clip(size - 1, 0, n)] * f[n - size] / f[n]  # S contains g, |S| = size
    w_out = -f[size] * f[np.clip(n - size - 1, 0, n)] / f[n]  # S does not contain g
    W = np.empty((n, 2**n))
    for g in range(n):
        has = ((idx >> g) & 1).astype(bool)
        W[g] = np.where(has, w_in, w_out)
    return W


def subset_index(groups) -> int:
    """Bitmask index of a set of group indices."""
    i = 0
    for g in groups:
        i |= 1 << int(g)
    return i


@dataclass
class Explanation:
    """Attribution of one decision. ``phi[g, a]`` is group g's share of p(action a)."""

    names: list[str]
    phi: np.ndarray  # (G, A)
    base: np.ndarray  # (A,) mean policy output over the background
    probs: np.ndarray  # (A,) policy output for the decision
    action: int
    values: np.ndarray  # (G,) representative raw value of each group (first entry)
    mask: np.ndarray | None = None
    table: np.ndarray | None = field(default=None, repr=False)  # (2^G, A) coalition values

    @property
    def n_actions(self) -> int:
        return int(self.probs.shape[0])

    def _w(self, target: str) -> np.ndarray:
        A = self.n_actions
        if target == "curtailment":
            return np.arange(A) / (A - 1)
        if target == "action":
            return np.eye(A)[self.action]
        if target == "any":
            w = np.ones(A)
            w[0] = 0.0
            return w
        raise ValueError(f"unknown target {target!r}")

    def attribution(self, target: str = "curtailment") -> np.ndarray:
        return self.phi @ self._w(target)

    def output(self, target: str = "curtailment") -> float:
        return float(self.probs @ self._w(target))

    def baseline(self, target: str = "curtailment") -> float:
        return float(self.base @ self._w(target))

    def ranking(self, target: str = "curtailment") -> np.ndarray:
        """Group indices, most important first (by absolute attribution)."""
        return np.argsort(-np.abs(self.attribution(target)), kind="stable")

    def efficiency_gap(self) -> float:
        """max |sum_g phi - (f(x) - E f)| over actions; zero up to rounding for exact values."""
        return float(np.abs(self.phi.sum(0) - (self.probs - self.base)).max())

    def top(self, k: int = 3, target: str = "curtailment") -> list[tuple[str, float, float]]:
        a = self.attribution(target)
        return [
            (self.names[g], float(self.values[g]), float(a[g])) for g in self.ranking(target)[:k]
        ]


class ShapExplainer:
    """Exact grouped Shapley values of a :class:`PPOFamilyAgent` actor."""

    def __init__(
        self,
        agent,
        background_obs: np.ndarray,
        background_ids: np.ndarray,
        explain_identity: bool = True,
        chunk: int = 262_144,
    ) -> None:
        if agent.base_mode == "ppo":
            raise NotImplementedError("the centralised single-agent actor has no household view")
        if getattr(agent, "pref_dim", 0):
            raise NotImplementedError("preference-conditioned actors are not supported yet")
        self.agent = agent
        self.obs_dim, self.n_agents = int(agent.obs_dim), int(agent.n_agents)
        self.bg_obs = np.asarray(background_obs, dtype=np.float32)
        self.bg_ids = np.asarray(background_ids, dtype=int)
        if self.bg_obs.ndim != 2 or self.bg_obs.shape[1] != self.obs_dim:
            raise ValueError("background_obs must be (B, obs_dim)")
        self.shared = bool(agent.cfg.share_params)
        self.groups = feature_groups(self.obs_dim)
        self.explain_identity = bool(explain_identity)
        self.names = [n for n, _ in self.groups] + ([IDENTITY] if explain_identity else [])
        self.G = len(self.names)
        self.chunk = int(chunk)
        idx = np.arange(2**self.G)
        self._present = ((idx[:, None] >> np.arange(self.G)[None, :]) & 1).astype(bool)  # (2^G, G)
        cols = np.zeros((self.G, self.obs_dim), bool)
        for g, (_, ix) in enumerate(self.groups):
            cols[g, list(ix)] = True
        self._obs_present = self._present.astype(np.float32) @ cols.astype(np.float32) > 0
        self.W = shapley_matrix(self.G)

    # ------------------------------------------------------------------ model
    @torch.no_grad()
    def probs(self, obs: np.ndarray, ids: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """Policy output (M, A) for household rows ``obs`` (M, obs_dim) with identities ``ids``."""
        ag = self.agent
        obs = np.asarray(obs, dtype=np.float32).reshape(-1, self.obs_dim)
        ids = np.array(np.broadcast_to(np.asarray(ids, dtype=int), (obs.shape[0],)))
        m = None
        if mask is not None:
            m = torch.as_tensor(np.asarray(mask), dtype=torch.bool, device=ag.device)
        out = np.empty((obs.shape[0], ag.n_actions), np.float32)
        for s in range(0, obs.shape[0], self.chunk):
            o = torch.as_tensor(obs[s : s + self.chunk], device=ag.device)
            i = torch.as_tensor(ids[s : s + self.chunk], device=ag.device)
            if self.shared:
                logits = ag.nets[0].actor(torch.cat([o, ag._eye[i]], -1))
            else:
                logits = torch.empty(o.shape[0], ag.n_actions, device=ag.device)
                for j in torch.unique(i).tolist():
                    sel = i == j
                    logits[sel] = ag.nets[j].actor(o[sel])
            if m is not None:
                logits = logits.masked_fill(~(m if m.dim() == 1 else m[s : s + self.chunk]), -1e9)
            out[s : s + self.chunk] = torch.softmax(logits, -1).cpu().numpy()
        return out

    # ------------------------------------------------------------------ Shapley
    def coalition_table(self, obs: np.ndarray, agent_id: int, mask=None) -> np.ndarray:
        """``v(S)`` for every coalition, (2^G, A): mean policy output with S kept, rest sampled."""
        x = np.asarray(obs, dtype=np.float32).reshape(self.obs_dim)
        nS, B = self._present.shape[0], self.bg_obs.shape[0]
        A = self.agent.n_actions
        table = np.empty((nS, A), np.float32)
        step = max(1, self.chunk // B)
        for s in range(0, nS, step):
            keep = self._obs_present[s : s + step]  # (c, obs_dim)
            c = keep.shape[0]
            rows = np.where(keep[:, None, :], x[None, None, :], self.bg_obs[None, :, :])
            if self.explain_identity:
                id_kept = self._present[s : s + step, -1]
                ids = np.where(id_kept[:, None], int(agent_id), self.bg_ids[None, :])
            else:
                ids = np.full((c, B), int(agent_id))
            p = self.probs(rows.reshape(c * B, -1), ids.reshape(-1), mask)
            table[s : s + step] = p.reshape(c, B, A).mean(1)
        return table

    def explain(self, obs, agent_id: int, mask=None, keep_table: bool = False) -> Explanation:
        table = self.coalition_table(obs, agent_id, mask).astype(np.float64)
        phi = self.W @ table
        x = np.asarray(obs, dtype=np.float32).reshape(self.obs_dim)
        probs = table[-1]
        vals = [float(x[ix[0]]) for _, ix in self.groups]
        if self.explain_identity:
            vals.append(float(agent_id))
        vals[0] = float((np.degrees(np.arctan2(x[0], x[1])) % 360) / 15.0)  # hour from sin/cos
        if len(self.groups[-1][1]) > 1:
            vals[len(self.groups) - 1] = float(np.argmax(x[list(self.groups[-1][1])]))
        return Explanation(
            names=list(self.names),
            phi=phi,
            base=table[0],
            probs=probs,
            action=int(np.argmax(probs)),
            values=np.asarray(vals),
            mask=None if mask is None else np.asarray(mask, bool),
            table=table if keep_table else None,
        )


# ---------------------------------------------------------------------- fidelity (m8-t4)
def sufficiency(table: np.ndarray, ranking, k: int, always=()) -> np.ndarray:
    """Policy output (A,) when only the top-``k`` groups of ``ranking`` (plus ``always``) are known."""
    return table[subset_index(list(ranking[:k]) + list(always))]


def deletion(table: np.ndarray, ranking, k: int, n_groups: int) -> np.ndarray:
    """Policy output (A,) when the top-``k`` groups of ``ranking`` are removed (resampled)."""
    gone = {int(g) for g in ranking[:k]}
    return table[subset_index(g for g in range(n_groups) if g not in gone)]


def fidelity_curve(table: np.ndarray, ranking, always=()) -> dict[str, np.ndarray]:
    """Action agreement and expected-curtailment error of the top-k explanation, k = 0..G.

    ``agree[k]`` is 1 when the policy restricted to the k top-ranked groups picks the action
    of the full policy; ``err[k]`` is the absolute error of the expected curtailment level
    (in units of the full curtailment range); ``del_change[k]`` is the change of the expected
    curtailment when those k groups are removed instead.
    """
    table = np.asarray(table, dtype=np.float64)
    G = int(np.log2(table.shape[0]))
    A = table.shape[1]
    lv = np.arange(A) / (A - 1)
    full = table[-1]
    act, out = int(np.argmax(full)), float(full @ lv)
    ranking = [g for g in ranking if g not in set(always)]
    agree, err, dchg = [], [], []
    for k in range(len(ranking) + 1):
        p = sufficiency(table, ranking, k, always)
        agree.append(float(np.argmax(p) == act))
        err.append(abs(float(p @ lv) - out))
        dchg.append(abs(float(deletion(table, ranking, k, G) @ lv) - out))
    return {"agree": np.array(agree), "err": np.array(err), "del_change": np.array(dchg)}


def describe(expl: Explanation, level_step_pct: float | None = None, k: int = 3) -> str:
    """One-sentence plain-language reading of an explanation (template refined in m8-t6)."""
    A = expl.n_actions
    lvl = f"level {expl.action} of {A - 1}"
    if level_step_pct is not None:
        lvl += f" ({expl.action * level_step_pct:.0f} % of flexible load)"
    parts = []
    for name, _val, a in expl.top(k):
        parts.append(f"{name} ({'+' if a >= 0 else '-'}{abs(a) * 100:.0f} pts)")
    txt = f"Curtailment {lvl}; expected level {expl.output() * 100:.0f} % of the range against "
    txt += (
        f"{expl.baseline() * 100:.0f} % on a typical hour. Main drivers: " + ", ".join(parts) + "."
    )
    if expl.mask is not None and not bool(expl.mask.all()):
        txt += f" Comfort shield limited the choice to levels 0-{int(np.flatnonzero(expl.mask).max())}."
    return txt


__all__ = [
    "BASE_FEATURES",
    "IDENTITY",
    "Explanation",
    "ShapExplainer",
    "feature_groups",
    "shapley_matrix",
    "subset_index",
    "sufficiency",
    "deletion",
    "fidelity_curve",
    "describe",
]
