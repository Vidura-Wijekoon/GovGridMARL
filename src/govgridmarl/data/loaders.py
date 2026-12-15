"""Loaders for residential load datasets: REDD and UK-DALE (task m2-t9).

Both loaders produce the same :class:`~govgridmarl.data.synthetic.LoadDataset`
structure as the synthetic generator so the environment can be switched
between sources with a config flag (``env.data.source``).

Access (see ``docs/data/datasets.md`` for the full procedure)
------------------------------------------------------------
* UK-DALE: UKERC Energy Data Centre, CC-BY 4.0. Download the *6-second
  house aggregate* channels (``house_<n>/channel_1.dat``) or the HDF5
  release; point ``load_ukdale`` at the extracted ``ukdale`` directory.
* REDD: request access from the MIT REDD maintainers (research licence,
  no redistribution). Use the low-frequency release; point ``load_redd`` at
  the ``low_freq`` directory.

Neither dataset is redistributed in this repository; ``data/raw`` is
git-ignored. When a path does not exist the loaders raise
:class:`FileNotFoundError` with the access instructions, so an experiment
never silently falls back to synthetic data.
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

from govgridmarl.data.synthetic import (
    GROUP_PARAMS,
    GROUPS,
    LoadDataset,
    assign_groups,
    default_price,
    default_pv,
    tag_vulnerability,
)

_ACCESS_HINT = "See docs/data/datasets.md for download / licence steps (task m2-t9)."


def _read_dat(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a UK-DALE / REDD ``channel_<k>.dat`` (unix_ts, watts) file."""
    arr = np.loadtxt(path, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr[:, 0], arr[:, 1]


def _daily_profile(ts: np.ndarray, watts: np.ndarray, horizon: int) -> np.ndarray:
    """Average a (timestamp, W) series into a mean day of ``horizon`` bins (kW)."""
    bins = ((ts % 86400) / 86400.0 * horizon).astype(int) % horizon
    sums = np.bincount(bins, weights=watts, minlength=horizon)
    counts = np.bincount(bins, minlength=horizon).astype(np.float64)
    counts[counts == 0] = np.nan
    prof = sums / counts / 1000.0
    # fill empty bins by interpolation
    if np.isnan(prof).any():
        idx = np.arange(horizon)
        ok = ~np.isnan(prof)
        prof = np.interp(idx, idx[ok], prof[ok])
    return prof


def _build_dataset(
    profiles: list[np.ndarray], horizon: int, seed: int, source: str, flex_share: float = 0.25
) -> LoadDataset:
    rng = np.random.default_rng(seed)
    base = np.stack(profiles)
    n = base.shape[0]
    # Group labels are not observable in the public data; assign by daily
    # energy tercile (low energy -> "low"), matching the synthetic convention.
    energy = base.sum(axis=1)
    order = np.argsort(energy)
    groups = [""] * n
    for rank, i in enumerate(order):
        groups[i] = GROUPS[min(2, rank * 3 // max(1, n))]
    if n < 3:  # degenerate: fall back to random assignment
        groups = assign_groups(n, rng)
    flex = base * flex_share
    vulnerable = tag_vulnerability(groups, np.random.default_rng(seed + 7))
    meta = [
        {
            "household": i,
            "group": groups[i],
            "daily_kwh": float(energy[i] * 24.0 / horizon),
            "comfort_tol": GROUP_PARAMS[groups[i]]["comfort_tol"],
            "vulnerable": vulnerable[i],
        }
        for i in range(n)
    ]
    return LoadDataset(
        base_kw=base,
        flexible_kw=flex,
        groups=groups,
        price=default_price(horizon),
        pv_kw=default_pv(horizon),
        dt_hours=24.0 / horizon,
        meta=meta,
        source=source,
    )


def load_ukdale(path: str | Path, horizon: int = 24, seed: int = 42) -> LoadDataset:
    """Load UK-DALE house aggregates (channel_1) into mean daily profiles."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"UK-DALE not found at {root}. {_ACCESS_HINT}")
    houses = sorted(root.glob("house_*/channel_1.dat"))
    if not houses:
        raise FileNotFoundError(f"No house_*/channel_1.dat under {root}. {_ACCESS_HINT}")
    profiles = [_daily_profile(*_read_dat(h), horizon) for h in houses]
    return _build_dataset(profiles, horizon, seed, source=f"ukdale({len(profiles)} houses)")


def load_redd(path: str | Path, horizon: int = 24, seed: int = 42) -> LoadDataset:
    """Load REDD low-frequency mains (channel_1 + channel_2) into daily profiles."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"REDD not found at {root}. {_ACCESS_HINT}")
    profiles = []
    for house in sorted(root.glob("house_*")):
        mains = [house / "channel_1.dat", house / "channel_2.dat"]
        series = [_read_dat(m) for m in mains if m.exists()]
        if not series:
            continue
        ts = series[0][0]
        watts = sum(np.interp(ts, s[0], s[1]) for s in series)
        profiles.append(_daily_profile(ts, watts, horizon))
    if not profiles:
        raise FileNotFoundError(f"No REDD houses with mains channels under {root}. {_ACCESS_HINT}")
    return _build_dataset(profiles, horizon, seed, source=f"redd({len(profiles)} houses)")


def load_lcl(
    n_households: int,
    horizon: int = 24,
    seed: int = 42,
    path: str | Path | None = None,
    cluster_size: int = 40,
) -> LoadDataset:
    """Household clusters built from the Low Carbon London smart-meter trial (m6-t4).

    ``path`` is ``data/processed/lcl_profiles.npz`` written by
    ``scripts/build_lcl_dataset.py`` (mean 2013 winter-weekday half-hourly profile per
    household + CACI ACORN group). Each agent is one cluster: its income group is drawn
    with the *measured* ACORN shares of the trial (Adversity -> low, Comfortable -> mid,
    Affluent -> high) and its per-home profile is the mean of ``cluster_size`` real
    households of that group sampled without replacement. Nothing about the level or the
    shape of the load is synthetic; only the split into flexible / inflexible load uses the
    group flexible shares of the synthetic generator (no appliance sub-metering in LCL).
    """
    from govgridmarl.data.synthetic import _gauss

    if path is None:
        path = Path(__file__).resolve().parents[3] / "data" / "processed" / "lcl_profiles.npz"
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run scripts/build_lcl_dataset.py")
    z = np.load(path, allow_pickle=False)
    prof, grp = z["profile_kw"].astype(float), z["group"].astype(str)
    if horizon not in (24, 48):
        raise ValueError("LCL profiles support horizon 24 or 48")
    if horizon == 24:
        prof = prof.reshape(len(prof), 24, 2).mean(axis=2)
    rng = np.random.default_rng(seed)
    shares = {g: float((grp == g).mean()) for g in GROUPS}
    groups = assign_groups(n_households, rng, shares)
    dt = 24.0 / horizon
    tt = (np.arange(horizon) + 0.5) * dt
    flex_shape = 0.5 + 0.5 * _gauss(tt, 18.0, 3.0)
    flex_shape = flex_shape / flex_shape.mean()
    base = np.zeros((n_households, horizon))
    flex = np.zeros_like(base)
    vulnerable = tag_vulnerability(groups, np.random.default_rng(seed + 7))
    meta = []
    for i, g in enumerate(groups):
        pool = np.flatnonzero(grp == g)
        pick = rng.choice(pool, size=min(cluster_size, len(pool)), replace=False)
        kw = prof[pick].mean(axis=0)
        par = GROUP_PARAMS[g]
        base[i] = kw
        flex[i] = np.minimum(kw * 0.9, kw * par["flex_share"] * flex_shape)
        meta.append(
            {
                "household": i,
                "group": g,
                "daily_kwh": float(kw.sum() * dt),
                "flex_share": par["flex_share"],
                "comfort_tol": par["comfort_tol"],
                "vulnerable": vulnerable[i],
                "lcl_households": int(len(pick)),
            }
        )
    return LoadDataset(
        base_kw=base,
        flexible_kw=flex,
        groups=groups,
        price=default_price(horizon),
        pv_kw=default_pv(horizon),
        dt_hours=dt,
        meta=meta,
        source=f"lcl(seed={seed}, {len(prof)} households, cluster={cluster_size})",
    )


# --------------------------------------------------------------------------- #
# Real calendar days (December 2026 revision)                                  #
# --------------------------------------------------------------------------- #
# Locked evaluation protocol for real data. Households and days are both split, so a
# policy is trained on one set of homes and days and judged on homes and days it has never
# seen. The test split is opened once, for the final table.
SPLITS = ("train", "val", "test")
LCL_DAY_SPLIT = {
    "train": ("2012-11-01", "2013-02-28"),
    "val": ("2013-11-01", "2013-12-20"),
    "test": ("2014-01-06", "2014-02-28"),
}
AUSGRID_DAY_SPLIT = {  # southern-hemisphere winter weekdays (June - August)
    "train": ("2010-07-01", "2011-08-31"),
    "val": ("2012-06-01", "2012-08-31"),
    "test": ("2013-06-01", "2013-06-30"),
}
HOUSEHOLD_SPLIT = (60, 80)  # crc32(id) % 100: < 60 train, < 80 validation, else locked test


def household_split(ids) -> np.ndarray:
    """Deterministic train / val / test label per household id (independent of any seed)."""
    import zlib

    h = np.array([zlib.crc32(str(i).encode()) % 100 for i in ids])
    return np.where(
        h < HOUSEHOLD_SPLIT[0], "train", np.where(h < HOUSEHOLD_SPLIT[1], "val", "test")
    )


@functools.lru_cache(maxsize=2)
def _npz(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _winter_weekdays(
    dates: np.ndarray, lo: str, hi: str, months: tuple[int, ...], weekend: bool = False
) -> np.ndarray:
    import pandas as pd

    d = pd.to_datetime(dates)
    hol = ((d.month == 12) & (d.day >= 24)) | ((d.month == 1) & (d.day <= 2))
    kind = (d.dayofweek >= 5) if weekend else (d.dayofweek < 5)
    ok = (d >= lo) & (d <= hi) & kind & d.month.isin(months) & ~hol
    return np.flatnonzero(np.asarray(ok))


def _flex_frac(groups, horizon: int, flex_shares: dict[str, float] | None) -> np.ndarray:
    """Flexible share of the load per cluster and step: group share x evening-weighted shape."""
    from govgridmarl.data.synthetic import _gauss

    dt = 24.0 / horizon
    tt = (np.arange(horizon) + 0.5) * dt
    shape = 0.5 + 0.5 * _gauss(tt, 18.0, 3.0)
    shape = shape / shape.mean()
    share = np.array(
        [(flex_shares or {}).get(g, GROUP_PARAMS[g]["flex_share"]) for g in groups], dtype=float
    )
    return np.minimum(0.9, share[:, None] * shape[None, :])


def _clusters_from_bank(
    kw: np.ndarray,
    hh_group: np.ndarray,
    pool: np.ndarray,
    days: np.ndarray,
    n_households: int,
    horizon: int,
    seed: int,
    cluster_size: int,
    shares: dict[str, float],
) -> tuple[np.ndarray, list[str], list[int], np.ndarray]:
    """Mean profile of ``cluster_size`` real households per agent, for every day in ``days``."""
    rng = np.random.default_rng(seed)
    groups = assign_groups(n_households, rng, shares)
    sub = kw[:, days, :]  # (H, D, 48) float16 view of the split's days
    complete = ~np.isnan(sub).any(axis=2)  # (H, D)
    good = pool & (complete.mean(axis=1) >= 0.9)
    bank = np.zeros((n_households, len(days), 48))
    sizes = []
    for i, g in enumerate(groups):
        cand = np.flatnonzero(good & (hh_group == g))
        if len(cand) == 0:
            raise ValueError(f"no households of group {g!r} in this split")
        pick = rng.choice(cand, size=min(cluster_size, len(cand)), replace=False)
        x = sub[pick].astype(np.float64)
        x[~complete[pick]] = np.nan  # a household contributes only its complete days
        bank[i] = np.nanmean(x, axis=0)
        sizes.append(int(len(pick)))
    keep = ~np.isnan(bank).any(axis=(0, 2))
    bank = bank[:, keep]
    if horizon == 24:
        bank = bank.reshape(n_households, bank.shape[1], 24, 2).mean(axis=3)
    elif horizon != 48:
        raise ValueError("real-day datasets support horizon 24 or 48")
    return bank, groups, sizes, days[keep]


def _real_dataset(bank, groups, sizes, labels, horizon, seed, flex_shares, source) -> LoadDataset:
    frac = _flex_frac(groups, horizon, flex_shares)
    base = bank.mean(axis=1)
    vulnerable = tag_vulnerability(groups, np.random.default_rng(seed + 7))
    dt = 24.0 / horizon
    meta = [
        {
            "household": i,
            "group": g,
            "daily_kwh": float(base[i].sum() * dt),
            "flex_share": float((frac[i] * base[i]).sum() / base[i].sum()),
            "comfort_tol": GROUP_PARAMS[g]["comfort_tol"],
            "vulnerable": vulnerable[i],
            "real_households": sizes[i],
        }
        for i, g in enumerate(groups)
    ]
    return LoadDataset(
        base_kw=base,
        flexible_kw=base * frac,
        groups=groups,
        price=default_price(horizon),
        pv_kw=default_pv(horizon),
        dt_hours=dt,
        meta=meta,
        source=source,
        day_bank=bank,
        flex_frac=frac,
        day_labels=[str(x) for x in labels],
    )


def load_lcl_daily(
    n_households: int,
    horizon: int = 48,
    seed: int = 42,
    path: str | Path | None = None,
    split: str = "train",
    cluster_size: int = 40,
    flex_shares: dict[str, float] | None = None,
    day_kind: str = "weekday",
    days_of: str | None = None,
) -> LoadDataset:
    """Clusters of real London households on real calendar days (``scripts/build_lcl_daily.py``).

    Only the *Std* arm of the trial is used (the ToU arm reacted to an experimental price in
    2013). Each agent is the mean of ``cluster_size`` households of one ACORN income group
    drawn from the households of ``split``; ``day_bank`` holds its measured half-hourly load
    on every winter weekday of that split (``day_kind="weekend"``: on every winter weekend day
    of the same window, days that no experiment up to 10 December 2026 has used).
    ``days_of`` takes the calendar window of another split for the households of ``split``
    (for example validation homes on the training winter: unseen homes, seen days); the test
    window stays reserved for the test households. Nothing about the level, the shape or the
    day-to-day variation of the load is synthetic. The split into flexible and inflexible
    load still is an assumption (``flex_shares``; default: the group shares of the
    synthetic generator), because the trial has no appliance sub-metering.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if day_kind not in ("weekday", "weekend"):
        raise ValueError("day_kind must be 'weekday' or 'weekend'")
    if days_of is not None and (days_of not in SPLITS or (days_of == "test") != (split == "test")):
        raise ValueError("days_of must be a split; the test window belongs to the test homes")
    if path is None:
        path = Path(__file__).resolve().parents[3] / "data" / "processed" / "lcl_daily.npz"
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found - run scripts/build_lcl_daily.py")
    z = _npz(str(path))
    hh_group = z["group"].astype(str)
    pool = (household_split(z["ids"]) == split) & (z["tariff"].astype(str) == "Std")
    days = _winter_weekdays(
        z["dates"],
        *LCL_DAY_SPLIT[days_of or split],
        months=(11, 12, 1, 2),
        weekend=day_kind == "weekend",
    )
    std = z["tariff"].astype(str) == "Std"
    shares = {
        g: float(((hh_group == g) & std).sum() / (np.isin(hh_group, GROUPS) & std).sum())
        for g in GROUPS
    }
    bank, groups, sizes, kept = _clusters_from_bank(
        z["kw"], hh_group, pool, days, n_households, horizon, seed, cluster_size, shares
    )
    return _real_dataset(
        bank,
        groups,
        sizes,
        z["dates"][kept],
        horizon,
        seed,
        flex_shares,
        f"lcl_daily(split={split}, seed={seed}, {int(pool.sum())} households, "
        f"{bank.shape[1]} {day_kind} days"
        f"{' of the ' + days_of + ' window' if days_of else ''}, cluster={cluster_size})",
    )


def load_ausgrid(
    n_households: int,
    horizon: int = 48,
    seed: int = 42,
    path: str | Path | None = None,
    split: str = "train",
    cluster_size: int = 15,
    flex_shares: dict[str, float] | None = None,
    day_kind: str = "weekday",
) -> LoadDataset:
    """Clusters of real Australian households (Ausgrid solar-home data, 300 homes, NSW).

    A second real source from another country and climate, used for transfer tests. Load is
    general consumption plus controlled load (``scripts/build_ausgrid_dataset.py``). The data
    has no socio-economic label: the income group is a *proxy*, the tercile of annual
    consumption, and results on it must not be read as fairness evidence between income groups.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if day_kind not in ("weekday", "weekend"):
        raise ValueError("day_kind must be 'weekday' or 'weekend'")
    if path is None:
        path = Path(__file__).resolve().parents[3] / "data" / "processed" / "ausgrid_daily.npz"
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found - run scripts/build_ausgrid_dataset.py")
    z = _npz(str(path))
    hh_group = z["group"].astype(str)
    pool = household_split(z["ids"]) == split
    days = _winter_weekdays(
        z["dates"], *AUSGRID_DAY_SPLIT[split], months=(6, 7, 8), weekend=day_kind == "weekend"
    )
    shares = {g: 1.0 / 3.0 for g in GROUPS}
    bank, groups, sizes, kept = _clusters_from_bank(
        z["kw"], hh_group, pool, days, n_households, horizon, seed, cluster_size, shares
    )
    return _real_dataset(
        bank,
        groups,
        sizes,
        z["dates"][kept],
        horizon,
        seed,
        flex_shares,
        f"ausgrid(split={split}, seed={seed}, {int(pool.sum())} households, "
        f"{bank.shape[1]} days, cluster={cluster_size})",
    )


def load_dataset(
    source: str, n_households: int, horizon: int, seed: int, path=None, **kwargs
) -> LoadDataset:
    """Dispatch on ``source`` in {synthetic, lcl, lcl_daily, ausgrid, ukdale, redd}."""
    from govgridmarl.data.synthetic import generate_profiles

    if source == "synthetic":
        return generate_profiles(n_households, horizon, seed)
    if source == "lcl":
        return load_lcl(n_households, horizon, seed, path)
    if source == "lcl_daily":
        return load_lcl_daily(n_households, horizon, seed, path, **kwargs)
    if source == "ausgrid":
        return load_ausgrid(n_households, horizon, seed, path, **kwargs)
    ds = load_ukdale(path, horizon, seed) if source == "ukdale" else load_redd(path, horizon, seed)
    if ds.n_households == n_households:
        return ds
    # Real sets have few houses (UK-DALE 5, REDD 6): resample with jitter.
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, ds.n_households, size=n_households)
    jit = np.exp(rng.normal(0, 0.15, size=(n_households, 1)))
    return LoadDataset(
        base_kw=ds.base_kw[idx] * jit,
        flexible_kw=ds.flexible_kw[idx] * jit,
        groups=[ds.groups[i] for i in idx],
        price=ds.price,
        pv_kw=ds.pv_kw,
        dt_hours=ds.dt_hours,
        meta=[dict(ds.meta[i], household=k) for k, i in enumerate(idx)],
        source=f"{ds.source} resampled to {n_households}",
    )


__all__ = [
    "load_ukdale",
    "load_redd",
    "load_lcl",
    "load_lcl_daily",
    "load_ausgrid",
    "load_dataset",
    "household_split",
    "LCL_DAY_SPLIT",
    "AUSGRID_DAY_SPLIT",
]
