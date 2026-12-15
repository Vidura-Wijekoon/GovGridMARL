"""Perfect-foresight optimisation baselines (mixed-integer linear programmes, HiGHS via SciPy).

Why this exists. Until December 2026 every learner was compared with a hand-written rule
only, so nobody could say how far 15 % peak reduction is from the best possible value. This
module computes that value for the environment's own action set:

* :func:`optimal_plan` - the best curtailment plan for one day when the whole day is known
  in advance. Without the voltage term its optimum is an **upper bound on the peak
  reduction of any controller that never breaks a comfort limit** (the solver's dual bound
  makes the statement rigorous even when the search stops at a time limit). With the
  voltage term it is a network-aware oracle: it first minimises the number of steps with an
  under-voltage and then the peak.
* :func:`fixed_schedule` - the best single daily schedule (one action per agent and step,
  the same every day) for a set of training days. It answers the question "is the learned
  policy more than a timetable?".

Model (same physics as ``GridMARLEnv.step``): level k of agent i at step t removes
``kappa_k * flex[i, t]``; a share ``rebound`` of it returns in equal parts over the next
``rebound_steps`` steps; the comfort limit holds for every prefix of the day,
``sum_{s<=t} curtailed <= theta_i * sum_{s<=t} flex`` (what the action mask enforces).
Voltages are linearised around the no-control operating point with sensitivities obtained
from the AC power flow by finite differences, and every plan is re-checked with the AC
power flow by executing it in the environment (:func:`run_plan`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass
class PlanResult:
    actions: np.ndarray  # (N, T) int level per agent and step
    peak_kw: float  # peak of the planned aggregate residential load (kW); mean over days
    base_peak_kw: float
    peak_reduction_pct: float  # of the plan (primal)
    bound_peak_reduction_pct: float  # from the dual bound: no feasible plan can do better
    violation_steps: int  # planned steps with an under-voltage (network-aware plans)
    status: str
    mip_gap: float


def _levels(n_levels: int, max_curtail: float) -> np.ndarray:
    return np.arange(n_levels) / max(1, n_levels - 1) * max_curtail


def _build(days, homes, theta, kappa, rebound, rebound_steps, eps_curtail, volt, w_violation):
    """Assemble the MILP for one or several days sharing one plan x[i, t, k]."""
    N, T = days[0][0].shape
    K1 = len(kappa) - 1
    nx = N * T * K1
    D = len(days)
    iM = nx + np.arange(D)  # one peak variable per day
    nz = T if volt is not None else 0
    iz = nx + D + np.arange(nz)
    nvar = nx + D + nz

    def xi(i, t):  # indices of x[i, t, 1..K-1]
        b = (i * T + t) * K1
        return np.arange(b, b + K1)

    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0

    def add(c, v, lb, ub):
        nonlocal r
        rows.extend([r] * len(c))
        cols.extend(c)
        vals.extend(v)
        lo.append(lb)
        hi.append(ub)
        r += 1

    for i in range(N):  # at most one level per agent and step
        for t in range(T):
            add(xi(i, t), np.ones(K1), -np.inf, 1.0)
    kap = kappa[1:]
    share = rebound / rebound_steps if rebound_steps > 0 else 0.0
    base_peaks = []
    for d, (base, flex) in enumerate(days):
        agg = (base * homes[:, None]).sum(axis=0)
        base_peaks.append(float(agg.max()))
        for t in range(T):  # aggregate served load <= M_d
            c, v = [], []
            for i in range(N):
                c.extend(xi(i, t))
                v.extend(-homes[i] * flex[i, t] * kap)
                for k in range(1, rebound_steps + 1):
                    if t - k >= 0:
                        c.extend(xi(i, t - k))
                        v.extend(homes[i] * share * flex[i, t - k] * kap)
            c.append(iM[d])
            v.append(-1.0)
            add(c, v, -np.inf, -agg[t])
        for i in range(N):  # comfort limit for every prefix of the day
            c, v, cap = [], [], 0.0
            for t in range(T):
                c.extend(xi(i, t))
                v.extend(flex[i, t] * kap)
                cap += flex[i, t]
                add(list(c), list(v), -np.inf, theta[i] * cap * (1.0 - 1e-6) - 1e-9)
    if volt is not None:  # linearised under-voltage, one binary "violating step" per t
        base, flex = days[0]
        S, v0, v_min, big = volt["S"], volt["v0"], volt["v_min"], volt.get("big", 0.2)
        mw = homes / 1000.0
        for t in range(T):
            for j in np.flatnonzero(v0[t] < v_min + volt.get("screen", 0.02)):
                c, v = [], []
                for i in range(N):
                    s = S[t][j, i] * mw[i]  # d V_j / d (kW per home of agent i)
                    c.extend(xi(i, t))
                    v.extend(-s * flex[i, t] * kap)
                    for k in range(1, rebound_steps + 1):
                        if t - k >= 0:
                            c.extend(xi(i, t - k))
                            v.extend(s * share * flex[i, t - k] * kap)
                c.append(iz[t])
                v.append(big)
                add(c, v, v_min + volt.get("margin", 0.0) - v0[t][j], np.inf)
    A = sparse.csr_matrix((vals, (rows, cols)), shape=(r, nvar))
    cost = np.zeros(nvar)
    for d in range(D):
        cost[iM[d]] = 1.0 / base_peaks[d] / D  # mean relative peak
    for i in range(N):  # tiny cost on curtailment: no pointless actions, unique-ish optimum
        for t in range(T):
            cost[xi(i, t)] += eps_curtail * kap / (N * T)
    if nz:
        cost[iz] = w_violation
    integrality = np.ones(nvar)
    integrality[iM] = 0
    lb = np.zeros(nvar)
    ub = np.ones(nvar)
    ub[iM] = np.inf
    return cost, A, np.array(lo), np.array(hi), integrality, lb, ub, base_peaks, (nx, iM, iz, K1)


def _solve(days, homes, theta, kappa, rebound, rebound_steps, volt, time_limit, gap, w_violation):
    eps = 1e-3
    cost, A, lo, hi, integ, lb, ub, base_peaks, (nx, iM, iz, K1) = _build(
        days, homes, theta, kappa, rebound, rebound_steps, eps, volt, w_violation
    )
    res = milp(
        cost,
        constraints=LinearConstraint(A, lo, hi),
        integrality=integ,
        bounds=Bounds(lb, ub),
        options={"time_limit": float(time_limit), "mip_rel_gap": float(gap), "disp": False},
    )
    if res.x is None:
        raise RuntimeError(f"MILP failed: {res.message}")
    N, T = days[0][0].shape
    x = res.x[:nx].reshape(N, T, K1)
    actions = np.where(x.max(axis=2) > 0.5, x.argmax(axis=2) + 1, 0).astype(int)
    rel_peak = float(np.mean([res.x[iM[d]] / base_peaks[d] for d in range(len(days))]))
    nviol = int(np.round(res.x[iz]).sum()) if len(iz) else 0
    # dual bound on the objective -> bound on the mean relative peak (the curtailment and
    # violation terms are >= 0, so objective >= mean relative peak)
    dual = float(getattr(res, "mip_dual_bound", np.nan))
    bound = 100.0 * (1.0 - dual) if np.isfinite(dual) and volt is None else float("nan")
    return PlanResult(
        actions=actions,
        peak_kw=float(np.mean([res.x[iM[d]] for d in range(len(days))])),
        base_peak_kw=float(np.mean(base_peaks)),
        peak_reduction_pct=100.0 * (1.0 - rel_peak),
        bound_peak_reduction_pct=bound,
        violation_steps=nviol,
        status=str(res.message),
        mip_gap=float(getattr(res, "mip_gap", np.nan)),
    )


def optimal_plan(
    base: np.ndarray,
    flex: np.ndarray,
    homes: np.ndarray,
    comfort_tol: np.ndarray,
    n_levels: int = 5,
    max_curtail: float = 0.6,
    rebound: float = 0.5,
    rebound_steps: int = 2,
    volt: dict | None = None,
    time_limit: float = 60.0,
    mip_rel_gap: float = 1e-3,
    w_violation: float = 1.0,
) -> PlanResult:
    """Best plan for one day with perfect foresight. ``base``/``flex``: (N, T) kW per home."""
    return _solve(
        [(np.asarray(base, float), np.asarray(flex, float))],
        np.asarray(homes, float),
        np.asarray(comfort_tol, float),
        _levels(n_levels, max_curtail),
        rebound,
        rebound_steps,
        volt,
        time_limit,
        mip_rel_gap,
        w_violation,
    )


def fixed_schedule(
    days: list[tuple[np.ndarray, np.ndarray]],
    homes: np.ndarray,
    comfort_tol: np.ndarray,
    n_levels: int = 5,
    max_curtail: float = 0.6,
    rebound: float = 0.5,
    rebound_steps: int = 2,
    time_limit: float = 120.0,
    mip_rel_gap: float = 5e-3,
) -> PlanResult:
    """Best single timetable for all ``days`` (list of (base, flex)); minimises the mean peak."""
    return _solve(
        [(np.asarray(b, float), np.asarray(f, float)) for b, f in days],
        np.asarray(homes, float),
        np.asarray(comfort_tol, float),
        _levels(n_levels, max_curtail),
        rebound,
        rebound_steps,
        None,
        time_limit,
        mip_rel_gap,
        1.0,
    )


# ------------------------------------------------------------------ environment glue
def env_day_inputs(env, day: int | None = None, seed: int | None = None, day_scale: float = 1.0):
    """Reset ``env`` on a day and return (base, flex) of that day, both (N, T) kW per home."""
    opts = {"day_scale": day_scale}
    if day is not None:
        opts["day"] = int(day)
    env.reset(seed=seed, options=opts)
    return env._base.copy(), env._flex.copy()


def voltage_sensitivity(env, base: np.ndarray, delta_mw: float = 0.01) -> dict:
    """No-control voltages and dV/dP of every bus w.r.t. every agent's load, per step.

    Finite differences on the environment's own AC power flow: ``S[t][j, i]`` is the change
    of the voltage at bus j (pu) per MW of additional load of agent i at step t.
    """
    pf = env._pf
    T = base.shape[1]
    S, v0 = [], []
    for t in range(T):
        p0 = base[:, t] * env.homes / 1000.0
        bg = env.background_factor * env._bg_shape[t]
        r0 = pf.solve(p0, bg)
        v0.append(r0.vm_pu.copy())
        s = np.zeros((pf.n_bus, len(p0)))
        for i in range(len(p0)):
            p = p0.copy()
            p[i] += delta_mw
            s[:, i] = (pf.solve(p, bg).vm_pu - r0.vm_pu) / delta_mw
        S.append(s)
    return {"S": S, "v0": v0, "v_min": env.v_min}


def run_plan(
    env,
    actions: np.ndarray,
    day: int | None = None,
    seed: int | None = None,
    day_scale: float = 1.0,
    use_mask: bool = True,
) -> dict:
    """Execute an (N, T) action table in ``env`` (AC power flow) and return the episode summary.

    With ``use_mask`` a level the comfort mask forbids is replaced by the highest allowed
    level below it (what a shielded controller would do).
    """
    opts = {"day_scale": day_scale}
    if day is not None:
        opts["day"] = int(day)
    env.reset(seed=seed, options=opts)
    agents = list(env.possible_agents)
    t, info = 0, {}
    while env.agents:
        a = np.asarray(actions[:, t], dtype=int)
        if use_mask:
            m = env.action_mask()
            lv = np.arange(m.shape[1])
            a = np.where(m & (lv[None, :] <= a[:, None]), lv[None, :], 0).max(axis=1)
        _, _, _, _, info = env.step({ag: int(a[i]) for i, ag in enumerate(agents)})
        t += 1
    return info[agents[0]]["episode"]
