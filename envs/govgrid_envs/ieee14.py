"""IEEE-14 bus system via pandapower (tasks m1-t14, m2-t11).

Provides the canonical 14-bus network, a Newton-Raphson power-flow helper
(m1-t14), and the household-to-bus mapping plus a fast repeated power-flow
solver used by the multi-agent environment (m2-t11).

Design notes (m2-t11)
---------------------
* ``case14`` has 11 load buses (1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13 in
  0-based pandapower indexing). Household agents are *residential clusters*
  (``homes_per_agent`` homes each, default 2,000) so that their MW-scale
  demand is visible to the network. They are attached round-robin to the
  low-voltage load buses first (buses 8-13 sit behind the transformers and
  are the electrically weakest), then the remaining load buses.
* The original case14 loads are kept as an uncontrollable *background*
  (commercial / industrial) demand, modulated by a mild diurnal factor.
* ``case14`` ships without thermal limits (``max_i_ka`` = 42 kA,
  transformers 9,900 MVA), so no line could ever overload. We impose
  synthetic ratings at ``rating_factor`` x the nominal base-case current
  (default 1.5, i.e. 50 % headroom), a standard trick in RL-on-IEEE-cases
  studies. The factor is a config knob and is documented in the Methods.
* Power flow: LightSim2Grid's ``GridModel`` (C++ Newton-Raphson, ~0.1 ms
  per solve on IEEE-14) with a transparent fallback to ``pandapower.runpp``
  (~20 ms). Both give identical results to 1e-6 pu (checked in tests).
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

# LV / weak buses first (behind transformers), then the HV load buses.
IEEE14_LOAD_BUS_PRIORITY: tuple[int, ...] = (8, 9, 10, 11, 12, 13, 4, 3, 1, 2, 5)


def load_ieee14():
    """Return the pandapower IEEE-14 network (task m1-t14).

    Uses pandapower's built-in ``case14`` — the standard IEEE 14-bus test
    system (14 buses, 4 generators + slack, 11 loads, 15 lines + 5
    transformers = 20 branches), 100 MVA base.
    """
    import pandapower.networks as pn

    return pn.case14()


def run_power_flow(net, algorithm: str = "nr", **kwargs) -> bool:
    """Run power flow on ``net`` and return convergence status (task m1-t14)."""
    import pandapower as pp

    kwargs.setdefault("numba", False)
    pp.runpp(net, algorithm=algorithm, **kwargs)
    return bool(net.converged)


def power_balance(net) -> dict[str, Any]:
    """Return a generation / load / loss balance summary after a solved flow.

    All quantities in MW / Mvar. ``ext_grid`` (slack) injections are included
    in generation. Shunt elements (e.g. the case14 capacitor) are treated as
    consumption with sign, so a capacitor injecting reactive power shows a
    negative ``shunt_q_mvar``. Mismatch = generation - load - losses - shunt;
    it should be ~0 for a converged solve.
    """
    gen_p = float(net.res_ext_grid.p_mw.sum()) + float(net.res_gen.p_mw.sum())
    gen_q = float(net.res_ext_grid.q_mvar.sum()) + float(net.res_gen.q_mvar.sum())
    load_p = float(net.res_load.p_mw.sum())
    load_q = float(net.res_load.q_mvar.sum())
    loss_p = float(net.res_line.pl_mw.sum()) + float(net.res_trafo.pl_mw.sum())
    loss_q = float(net.res_line.ql_mvar.sum()) + float(net.res_trafo.ql_mvar.sum())
    shunt_p = float(net.res_shunt.p_mw.sum()) if len(net.shunt) else 0.0
    shunt_q = float(net.res_shunt.q_mvar.sum()) if len(net.shunt) else 0.0
    return {
        "gen_p_mw": gen_p,
        "gen_q_mvar": gen_q,
        "load_p_mw": load_p,
        "load_q_mvar": load_q,
        "loss_p_mw": loss_p,
        "loss_q_mvar": loss_q,
        "shunt_p_mw": shunt_p,
        "shunt_q_mvar": shunt_q,
        "mismatch_p_mw": gen_p - load_p - loss_p - shunt_p,
        "mismatch_q_mvar": gen_q - load_q - loss_q - shunt_q,
    }


# --------------------------------------------------------------------------- #
# m2-t11: household mapping                                                    #
# --------------------------------------------------------------------------- #
def load_case(case: str = "ieee14"):
    """pandapower network for a supported case (``ieee14`` | ``ieee118``)."""
    import copy

    return copy.deepcopy(_load_case_cached(case))


@functools.lru_cache(maxsize=4)
def _load_case_cached(case: str):
    import pandapower.networks as pn

    if case == "ieee14":
        return pn.case14()
    if case == "ieee118":
        return pn.case118()  # ~10 s JSON parse: cached, callers get a deep copy
    if case == "feeder33":
        # IEEE 33-bus radial distribution feeder (Baran & Wu 1989), 12.66 kV, 32 load buses,
        # 3.715 MW + 2.3 Mvar nominal. The five normally-open tie switches are removed so the
        # network is the radial operating configuration (and every remaining line is in service).
        import pandapower as pp

        net = pn.case33bw()
        pp.drop_lines(net, net.line.index[~net.line.in_service.astype(bool)].tolist())
        return net
    raise ValueError(f"unsupported case {case!r}; choose 'ieee14', 'ieee118' or 'feeder33'")


@functools.lru_cache(maxsize=4)
def load_bus_priority(case: str = "ieee14") -> tuple[int, ...]:
    """Load buses ordered weakest first (where residential clusters are attached).

    IEEE-14 keeps the hand-checked order of m2-t11 (LV buses behind the
    transformers first). For IEEE-118 the order is computed: load buses sorted
    by nominal voltage level, then by base-case voltage magnitude (lowest
    first) - the same electrical-weakness criterion, automated (m6-t1).
    """
    if case == "ieee14":
        return IEEE14_LOAD_BUS_PRIORITY
    import pandapower as pp

    net = load_case(case)
    pp.runpp(net, numba=False)
    buses = sorted(set(net.load.bus.astype(int)))
    return tuple(sorted(buses, key=lambda b: (net.bus.vn_kv[b], net.res_bus.vm_pu[b])))


def default_wind_bus(case: str = "ieee14") -> int:
    """Bus of the transmission-connected wind farm: B2 on IEEE-14, largest PV-bus unit otherwise."""
    if case == "ieee14":
        return WIND_BUS
    net = load_case(case)
    if len(net.gen) == 0:  # distribution feeder: no generators, park the (unused) unit at the slack
        return int(net.ext_grid.bus.iloc[0])
    return int(net.gen.bus[net.gen.p_mw.idxmax()])


def household_bus_map(n_households: int, case: str = "ieee14") -> list[int]:
    """Round-robin assignment of household clusters to the case's load buses (weakest first)."""
    prio = load_bus_priority(case)
    return [prio[i % len(prio)] for i in range(n_households)]


def attach_households(
    net, n_households: int, power_factor: float = 0.95, case: str = "ieee14"
) -> list[int]:
    """Add one controllable load per household cluster; return pandapower load ids.

    Loads start at 0 MW and are driven by the environment each step. The
    reactive power follows the active power at a fixed lagging power factor.
    """
    import pandapower as pp

    buses = household_bus_map(n_households, case)
    ids = []
    for i, b in enumerate(buses):
        ids.append(
            int(
                pp.create_load(
                    net, bus=b, p_mw=0.0, q_mvar=0.0, name=f"household_{i}", controllable=True
                )
            )
        )
    net.load.loc[ids, "power_factor"] = power_factor
    return ids


WIND_BUS = 1  # B2 (135 kV generator bus): transmission-connected wind farm


def attach_renewables(
    net, load_buses: list[int], wind_bus: int = WIND_BUS
) -> tuple[list[int], int]:
    """Add static generators for distributed PV (one per load bus) and one wind farm.

    Returns ``(pv_sgen_ids, wind_sgen_id)``. All start at 0 MW; the environment
    drives them each step from the renewable-share scenario (see
    :class:`~govgrid_envs.grid_marl_env.GridMARLEnv`). Renewables are modelled
    as PQ injections at unity power factor (inverter-interfaced), so they
    displace slack-bus generation and change bus voltages / branch flows.
    """
    import pandapower as pp

    pv_ids = [
        int(pp.create_sgen(net, bus=b, p_mw=0.0, q_mvar=0.0, name=f"pv_bus{b}")) for b in load_buses
    ]
    wind_id = int(pp.create_sgen(net, bus=wind_bus, p_mw=0.0, q_mvar=0.0, name="wind_farm"))
    return pv_ids, wind_id


def set_thermal_limits(net, rating_factor: float = 1.5, floor_frac: float = 0.0) -> np.ndarray:
    """Impose synthetic line / transformer ratings at ``rating_factor`` x base flow.

    ``case14`` has no meaningful ratings; this makes the branch-loading
    constraint meaningful. Must be called on the *nominal* network (before
    households are energised). Line ratings are written to ``max_i_ka``
    (only used by pandapower for ``loading_percent``). Transformer ratings
    are **returned** (MVA) rather than written to ``sn_mva`` because
    pandapower defines ``vk_percent`` relative to ``sn_mva`` — changing it
    would change the transformer impedance.
    """
    import pandapower as pp

    pp.runpp(net, numba=False)
    i_line = np.maximum(net.res_line.i_ka.values, 1e-3)
    s_trafo = np.maximum(
        np.hypot(net.res_trafo.p_hv_mw.values, net.res_trafo.q_hv_mvar.values), 1.0
    )
    if floor_frac > 0:
        # m6-t1: lightly loaded branches get at least ``floor_frac`` x the median rating of
        # their voltage level, which removes the near-zero-rating artefact seen in the N-1
        # screen (branches rated from a near-zero nominal flow).
        vn = net.bus.vn_kv.values[net.line.from_bus.values.astype(int)]
        for v in np.unique(vn):
            m = vn == v
            i_line[m] = np.maximum(i_line[m], floor_frac * np.median(i_line[m]))
        s_trafo = np.maximum(s_trafo, floor_frac * np.median(s_trafo))
    net.line["max_i_ka"] = i_line * rating_factor
    return s_trafo * rating_factor


def background_shape(horizon: int = 24) -> np.ndarray:
    """Mild commercial/industrial diurnal factor for the case14 background loads."""
    t = (np.arange(horizon) + 0.5) * (24.0 / horizon)
    s = 0.85 + 0.25 * np.exp(-0.5 * ((t - 13.0) / 4.0) ** 2)
    return s


# --------------------------------------------------------------------------- #
# Fast repeated power flow                                                     #
# --------------------------------------------------------------------------- #
@dataclass
class PFResult:
    converged: bool
    vm_pu: np.ndarray  # (n_bus,)
    line_loading: np.ndarray  # (n_line,) fraction of rating (1.0 = 100 %)
    trafo_loading: np.ndarray  # (n_trafo,)
    slack_p_mw: float  # total conventional generation incl. slack (MW)
    losses_mw: float
    ren_p_mw: float = 0.0  # total renewable injection (PV + wind) this step (MW)
    ext_grid_p_mw: float = 0.0  # slack bus injection alone (negative = export)
    gen_p_mw: tuple = ()  # per generator (case14 order), MW
    n_iter: int = -1  # Newton-Raphson iterations (pandapower backend only)

    @property
    def max_loading(self) -> float:
        tr = float(self.trafo_loading.max()) if len(self.trafo_loading) else 0.0
        return float(max(self.line_loading.max(), tr))


class Ieee14PowerFlow:
    """Repeated AC power flow on IEEE-14 with per-step load updates.

    Parameters
    ----------
    n_households:
        Number of household cluster loads to attach (see :func:`attach_households`).
    rating_factor:
        Synthetic thermal rating multiplier (see :func:`set_thermal_limits`).
    backend:
        ``"auto"`` (LightSim2Grid if importable, else the built-in NumPy solver),
        ``"lightsim"``, ``"numpy"`` or ``"pandapower"``.
    """

    def __init__(
        self,
        n_households: int,
        rating_factor: float = 1.5,
        backend: str = "auto",
        case: str = "ieee14",
        rating_floor: float | None = None,
        nominal_household_mw: np.ndarray | None = None,
        slack_vm: float | None = None,
    ):
        import pandapower as pp

        self.case = case
        self.net = load_case(case)
        if slack_vm is not None:  # substation / slack voltage set-point (pu)
            self.net.ext_grid["vm_pu"] = float(slack_vm)
        if rating_floor is None:  # IEEE-14 keeps the Phase-1 ratings; larger cases use the floor
            rating_floor = 0.0 if case == "ieee14" else 0.5
        self.background_ids = list(self.net.load.index)
        self.background_p = self.net.load.p_mw.values.copy()
        self.background_q = self.net.load.q_mvar.values.copy()
        if nominal_household_mw is None:
            # IEEE-14 (Phase 1): ratings from the case's own base flows, households added after
            trafo_rating = set_thermal_limits(self.net, rating_factor, rating_floor)
            self.household_ids = attach_households(self.net, n_households, case=case)
        else:
            # m6-t1: ratings from the *envelope* of the daily operating range (background
            # 0.85-1.10, clusters at 30-100 % of their peak). With all load variation taken
            # by the slack bus, a single snapshot under-rates the branches near it.
            import pandapower as pp

            self.household_ids = attach_households(self.net, n_households, case=case)
            nom = np.asarray(nominal_household_mw, dtype=float)
            tan_phi = float(np.tan(np.arccos(0.95)))
            i_env = np.zeros(len(self.net.line))
            s_env = np.zeros(len(self.net.trafo))
            for bg in (0.85, 1.0, 1.10):
                for hh in (0.3, 1.0):
                    self.net.load.loc[self.background_ids, "p_mw"] = self.background_p * bg
                    self.net.load.loc[self.background_ids, "q_mvar"] = self.background_q * bg
                    self.net.load.loc[self.household_ids, "p_mw"] = nom * hh
                    self.net.load.loc[self.household_ids, "q_mvar"] = nom * hh * tan_phi
                    pp.runpp(self.net, numba=False)
                    i_env = np.maximum(i_env, self.net.res_line.i_ka.values)
                    s_env = np.maximum(
                        s_env,
                        np.hypot(
                            self.net.res_trafo.p_hv_mw.values, self.net.res_trafo.q_hv_mvar.values
                        ),
                    )
            self.net.load.loc[self.background_ids, "p_mw"] = self.background_p
            self.net.load.loc[self.background_ids, "q_mvar"] = self.background_q
            self.net.load.loc[self.household_ids, ["p_mw", "q_mvar"]] = 0.0
            vn = self.net.bus.vn_kv.values[self.net.line.from_bus.values.astype(int)]
            for v in np.unique(vn):
                m = vn == v
                i_env[m] = np.maximum(i_env[m], rating_floor * np.median(i_env[m]))
            if len(s_env):
                s_env = np.maximum(s_env, max(1.0, rating_floor * float(np.median(s_env))))
            self.net.line["max_i_ka"] = np.maximum(i_env, 1e-3) * rating_factor
            trafo_rating = s_env * rating_factor
        self.household_buses = self.net.load.loc[self.household_ids, "bus"].astype(int).tolist()
        self.load_buses = self.net.load.loc[self.background_ids, "bus"].astype(int).tolist()
        self.wind_bus = default_wind_bus(case)
        self.pv_ids, self.wind_id = attach_renewables(self.net, self.load_buses, self.wind_bus)
        self.n_bus = len(self.net.bus)
        self._line_rating = self.net.line.max_i_ka.values.copy()
        self._trafo_rating = trafo_rating
        if case != "ieee14" and backend in ("auto", "lightsim"):
            # LightSim2Grid's pandapower import does not reproduce case118 (voltages differ by
            # 1e-2 pu, branch loadings by up to 0.28 - checked 14 Nov 2026); the NumPy solver
            # matches pandapower to 1e-11 there, so larger cases always use it.
            backend = "numpy"
        self.backend = backend
        self._gm = None
        if backend in ("auto", "lightsim"):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    from lightsim2grid.gridmodel import init_from_pandapower

                    pp.runpp(self.net, numba=False)
                    self._gm = init_from_pandapower(self.net)
                self.backend = "lightsim"
            except Exception as exc:  # pragma: no cover - depends on install
                if backend == "lightsim":
                    raise
                warnings.warn(
                    f"LightSim2Grid unavailable ({exc}); using the built-in NumPy "
                    "Newton-Raphson backend",
                    stacklevel=2,
                )
                self.backend = "numpy"
        elif backend == "numpy":
            self.backend = "numpy"
        else:
            self.backend = "pandapower"
        self._V0 = np.ones(self.n_bus, dtype=complex)
        self.contingency: int | None = None
        if self.backend == "numpy":
            self._init_numpy()

    # -- built-in dense Newton-Raphson (m6: no native dependency) ---------------
    def _init_numpy(self) -> None:
        """Extract Ybus / Yf / Yt and the bus partition from one pandapower solve.

        The matrices are those pandapower itself builds (``net._ppc["internal"]``),
        so the NumPy backend solves exactly the same equations; only the loads,
        static generators and (for N-1) one branch change between solves.
        """
        import pandapower as pp

        net = self.net
        pp.runpp(net, numba=False)
        ppci = net._ppc["internal"]
        lut = net._pd2ppc_lookups["bus"]
        nb = ppci["bus"].shape[0]
        if nb != self.n_bus or ppci["branch"].shape[0] != len(net.line) + len(net.trafo):
            raise RuntimeError("numpy backend needs a fully in-service network at construction")
        self._np_base = float(ppci["baseMVA"])
        self._np_Y0 = np.asarray(ppci["Ybus"].todense(), dtype=complex)
        self._np_Yf0 = np.asarray(ppci["Yf"].todense(), dtype=complex)
        self._np_Yt0 = np.asarray(ppci["Yt"].todense(), dtype=complex)
        self._np_f = ppci["branch"][:, 0].real.astype(int)
        self._np_t = ppci["branch"][:, 1].real.astype(int)
        l0, l1 = net._pd2ppc_lookups["branch"]["line"]
        t0, t1 = net._pd2ppc_lookups["branch"].get("trafo", (l1, l1))
        self._np_line, self._np_trafo = slice(l0, l1), slice(t0, t1)
        self._np_ref = np.asarray(ppci["ref"], dtype=int)
        self._np_pv = np.asarray(ppci["pv"], dtype=int)
        self._np_pq = np.asarray(ppci["pq"], dtype=int)
        self._np_pvpq = np.concatenate([self._np_pv, self._np_pq])
        gen = ppci["gen"]
        gbus = gen[:, 0].real.astype(int)
        self._np_vset = np.ones(nb)
        self._np_vset[gbus] = gen[:, 5].real
        is_ref = np.isin(gbus, self._np_ref)
        self._np_pg_fixed = np.zeros(nb)
        np.add.at(self._np_pg_fixed, gbus[~is_ref], gen[~is_ref, 1].real)
        self._np_pg_list = gen[~is_ref, 1].real.copy()
        # element -> internal bus index
        self._np_bg_bus = lut[net.load.loc[self.background_ids, "bus"].values.astype(int)]
        self._np_hh_bus = lut[net.load.loc[self.household_ids, "bus"].values.astype(int)]
        self._np_pv_bus = lut[net.sgen.loc[self.pv_ids, "bus"].values.astype(int)]
        self._np_wind_bus = int(lut[int(net.sgen.loc[self.wind_id, "bus"])])
        vn = net.bus.vn_kv.values[net.line.from_bus.values.astype(int)]
        self._np_line_scale = self._np_base / (np.sqrt(3.0) * vn) / self._line_rating
        self._np_apply_outage(None)
        self._np_V = self._np_flat()

    def _np_flat(self) -> np.ndarray:
        return self._np_vset.astype(complex)

    def _np_apply_outage(self, line_idx: int | None) -> None:
        Y, Yf, Yt = self._np_Y0.copy(), self._np_Yf0.copy(), self._np_Yt0.copy()
        if line_idx is not None:
            k = self._np_line.start + int(line_idx)
            Y[self._np_f[k], :] -= Yf[k, :]
            Y[self._np_t[k], :] -= Yt[k, :]
            Yf[k, :] = 0.0
            Yt[k, :] = 0.0
        self._np_Y, self._np_Yf, self._np_Yt = Y, Yf, Yt
        self._np_V = self._np_flat()

    def _np_newton(self, sbus: np.ndarray, V0: np.ndarray, max_it: int = 30, tol: float = 1e-8):
        Y, pv, pq, pvpq = self._np_Y, self._np_pv, self._np_pq, self._np_pvpq
        V = V0.copy()
        V[self._np_ref] = self._np_vset[self._np_ref] * np.exp(1j * np.angle(V[self._np_ref]) * 0)
        V[pv] = self._np_vset[pv] * np.exp(1j * np.angle(V[pv]))
        npv, npq = len(pv), len(pq)
        for it in range(max_it + 1):
            Ibus = Y @ V
            mis = V * np.conj(Ibus) - sbus
            F = np.concatenate([mis[pvpq].real, mis[pq].imag])
            if not np.all(np.isfinite(F)):
                return V, False, it
            if np.max(np.abs(F)) < tol:
                return V, True, it
            Vn = V / np.abs(V)
            dS_dVm = V[:, None] * np.conj(Y * Vn[None, :]) + np.diag(np.conj(Ibus) * Vn)
            dS_dVa = 1j * V[:, None] * np.conj(np.diag(Ibus) - Y * V[None, :])
            J = np.block(
                [
                    [dS_dVa[np.ix_(pvpq, pvpq)].real, dS_dVm[np.ix_(pvpq, pq)].real],
                    [dS_dVa[np.ix_(pq, pvpq)].imag, dS_dVm[np.ix_(pq, pq)].imag],
                ]
            )
            try:
                dx = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                return V, False, it
            Va, Vm = np.angle(V), np.abs(V)
            Va[pvpq] += dx[: npv + npq]
            Vm[pq] += dx[npv + npq :]
            V = Vm * np.exp(1j * Va)
        return V, False, max_it

    def _solve_numpy(self, hp, hq, bp, bq, pv, wind) -> PFResult:
        nb, base = self.n_bus, self._np_base
        pd = np.zeros(nb)
        qd = np.zeros(nb)
        np.add.at(pd, self._np_bg_bus, bp)
        np.add.at(qd, self._np_bg_bus, bq)
        np.add.at(pd, self._np_hh_bus, hp)
        np.add.at(qd, self._np_hh_bus, hq)
        psg = np.zeros(nb)
        np.add.at(psg, self._np_pv_bus, pv)
        psg[self._np_wind_bus] += wind
        sbus = (self._np_pg_fixed + psg - pd - 1j * qd) / base
        V, ok, it = self._np_newton(sbus, self._np_V)
        if not ok:  # retry from the flat start before declaring divergence
            V, ok, it = self._np_newton(sbus, self._np_flat())
        if not ok or np.abs(V).min() < 0.5:
            self._np_V = self._np_flat()
            return self._diverged()
        self._np_V = V
        If, It = self._np_Yf @ V, self._np_Yt @ V
        i_line = np.maximum(np.abs(If[self._np_line]), np.abs(It[self._np_line]))
        line_loading = i_line * self._np_line_scale
        sf = V[self._np_f[self._np_trafo]] * np.conj(If[self._np_trafo]) * base
        trafo_loading = np.abs(sf) / self._trafo_rating
        s_inj = V * np.conj(self._np_Y @ V) * base
        ref = self._np_ref
        slack_p = float((s_inj[ref].real + pd[ref] - psg[ref] - self._np_pg_fixed[ref]).sum())
        gen_total = float(self._np_pg_list.sum() + slack_p)
        ren_total = float(pv.sum() + wind)
        total_load = float(hp.sum() + bp.sum())
        return PFResult(
            True,
            np.abs(V),
            line_loading,
            trafo_loading,
            slack_p_mw=gen_total,
            losses_mw=gen_total + ren_total - total_load,
            ren_p_mw=ren_total,
            ext_grid_p_mw=slack_p,
            gen_p_mw=tuple(float(x) for x in self._np_pg_list) + (slack_p,),
            n_iter=int(it),
        )

    # -- N-1 contingencies (m5-t12) -------------------------------------------
    def set_contingency(self, line_idx: int | None) -> None:
        """Take one line out of service (``None`` restores the intact network).

        Ratings stay those of the intact nominal case, so the remaining branches
        carry the diverted flow against their original limits - the standard
        N-1 security check. Islanding contingencies are reported as diverged.
        """
        if self.contingency is not None:
            self._set_line(self.contingency, True)
        self.contingency = None if line_idx is None else int(line_idx)
        if self.contingency is not None:
            if not 0 <= self.contingency < len(self.net.line):
                raise ValueError(f"line index out of range: {self.contingency}")
            self._set_line(self.contingency, False)

    def _set_line(self, idx: int, in_service: bool) -> None:
        if self.backend == "numpy":  # matrices are edited directly; net stays intact
            self._np_apply_outage(None if in_service else int(idx))
            return
        self.net.line.loc[idx, "in_service"] = bool(in_service)
        if self.backend == "lightsim" and self._gm is not None:
            if in_service:
                self._gm.reactivate_powerline(int(idx))
            else:
                self._gm.deactivate_powerline(int(idx))

    @property
    def n_lines(self) -> int:
        return int(len(self.net.line))

    # -- API -----------------------------------------------------------------
    def solve(
        self,
        household_p_mw: np.ndarray,
        background_factor: float = 1.0,
        power_factor: float = 0.95,
        pv_mw: np.ndarray | None = None,
        wind_mw: float = 0.0,
    ) -> PFResult:
        """Set household loads (MW), background scaling and renewable injections, then solve.

        ``pv_mw`` is one value per load bus (order = ``self.load_buses``); ``wind_mw``
        is the wind-farm injection at ``self.wind_bus``. Both default to zero
        (the Phase-1 baseline without renewables).
        """
        tan_phi = float(np.tan(np.arccos(power_factor)))
        hp = np.asarray(household_p_mw, dtype=float)
        hq = hp * tan_phi
        bp = self.background_p * background_factor
        bq = self.background_q * background_factor
        pv = np.zeros(len(self.pv_ids)) if pv_mw is None else np.asarray(pv_mw, dtype=float)
        if self.backend == "lightsim":
            return self._solve_lightsim(hp, hq, bp, bq, pv, float(wind_mw))
        if self.backend == "numpy":
            return self._solve_numpy(hp, hq, bp, bq, pv, float(wind_mw))
        return self._solve_pandapower(hp, hq, bp, bq, pv, float(wind_mw))

    def _solve_lightsim(self, hp, hq, bp, bq, pv, wind) -> PFResult:
        gm = self._gm
        for k, lid in enumerate(self.background_ids):
            gm.change_p_load(lid, float(bp[k]))
            gm.change_q_load(lid, float(bq[k]))
        for k, lid in enumerate(self.household_ids):
            gm.change_p_load(lid, float(hp[k]))
            gm.change_q_load(lid, float(hq[k]))
        for k, sid in enumerate(self.pv_ids):
            gm.change_p_sgen(sid, float(pv[k]))
        gm.change_p_sgen(self.wind_id, wind)
        V = gm.ac_pf(self._V0.copy(), 30, 1e-7)
        if V.shape[0] == 0:  # diverged
            return self._diverged()
        vm = np.abs(V)
        _, _, _, a_line = gm.get_line_res1()
        p_hv, q_hv, _, _ = gm.get_trafo_res1()
        line_loading = np.asarray(a_line) / self._line_rating
        trafo_loading = np.hypot(p_hv, q_hv) / self._trafo_rating
        gen_p, _, _ = gm.get_gen_res()
        total_load = float(hp.sum() + bp.sum())
        gen_total = float(np.sum(gen_p))
        ren_total = float(pv.sum() + wind)
        return PFResult(
            True,
            vm,
            line_loading,
            trafo_loading,
            slack_p_mw=gen_total,
            losses_mw=gen_total + ren_total - total_load,
            ren_p_mw=ren_total,
            ext_grid_p_mw=float(gen_p[-1]),  # LightSim appends the slack after the gens
            gen_p_mw=tuple(float(x) for x in gen_p),
        )

    def _solve_pandapower(self, hp, hq, bp, bq, pv, wind) -> PFResult:
        import pandapower as pp

        net = self.net
        net.load.loc[self.background_ids, "p_mw"] = bp
        net.load.loc[self.background_ids, "q_mvar"] = bq
        net.load.loc[self.household_ids, "p_mw"] = hp
        net.load.loc[self.household_ids, "q_mvar"] = hq
        net.sgen.loc[self.pv_ids, "p_mw"] = pv
        net.sgen.loc[self.wind_id, "p_mw"] = wind
        try:
            pp.runpp(net, numba=False, init="results")
        except Exception:
            return self._diverged()
        if not net.converged:
            return self._diverged()
        gen_total = float(net.res_ext_grid.p_mw.sum() + net.res_gen.p_mw.sum())
        return PFResult(
            True,
            net.res_bus.vm_pu.values.copy(),
            net.res_line.loading_percent.values / 100.0,
            np.hypot(net.res_trafo.p_hv_mw.values, net.res_trafo.q_hv_mvar.values)
            / self._trafo_rating,
            slack_p_mw=gen_total,
            losses_mw=float(net.res_line.pl_mw.sum() + net.res_trafo.pl_mw.sum()),
            ren_p_mw=float(pv.sum() + wind),
            ext_grid_p_mw=float(net.res_ext_grid.p_mw.sum()),
            gen_p_mw=tuple(float(x) for x in net.res_gen.p_mw.values)
            + (float(net.res_ext_grid.p_mw.sum()),),
            n_iter=int(net._ppc.get("iterations", -1)) if getattr(net, "_ppc", None) else -1,
        )

    def _diverged(self) -> PFResult:
        return PFResult(
            False,
            np.zeros(self.n_bus),
            np.full(len(self._line_rating), 2.0),
            np.full(len(self._trafo_rating), 2.0),
            0.0,
            0.0,
        )


GridPowerFlow = Ieee14PowerFlow  # the class serves IEEE-14 and IEEE-118 (m6-t9)

__all__ = [
    "IEEE14_LOAD_BUS_PRIORITY",
    "load_ieee14",
    "load_case",
    "load_bus_priority",
    "default_wind_bus",
    "run_power_flow",
    "power_balance",
    "household_bus_map",
    "attach_households",
    "attach_renewables",
    "WIND_BUS",
    "set_thermal_limits",
    "background_shape",
    "PFResult",
    "Ieee14PowerFlow",
    "GridPowerFlow",
]
