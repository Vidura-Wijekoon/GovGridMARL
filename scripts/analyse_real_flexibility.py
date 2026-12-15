#!/usr/bin/env python3
"""How flexible are real households? Three measured answers (December 2026 revision).

Until now the flexible share of the load was an assumption (15 / 25 / 35 % of daily energy
for the low / middle / high income group) supported by one French house. This script
replaces the assumption by measurements:

1. **Behavioural response to price, by income group** - the Low Carbon London dynamic
   time-of-use trial. In 2013, 1,100 households (ToU arm) saw a price that was high, normal
   or low in each half-hour, announced a day ahead; 4,400 households (Std arm) paid a flat
   price. For every half-hour of 2013 we take the ratio of the mean load of the two arms
   (same ACORN group, same half-hour, so weather and time of day cancel) and compare the
   log-ratio in high-price (low-price) half-hours with normal-price half-hours of the same
   slot of the day. The result is the measured relative change of load under a price event.
2. **Technically switchable load** - the controlled-load circuit (off-peak hot water) of the
   Ausgrid homes, as a share of each home's energy, by consumption tercile.
3. The UCI sub-meter shares already in ``data/processed/uci_submeter_shares.json``.

Writes ``data/processed/real_flexibility.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
GROUPS = ("low", "mid", "high")


def dtou_response(z, n_boot: int = 2000, seed: int = 0) -> dict:
    dates = pd.to_datetime(z["dates"])
    y13 = np.flatnonzero(dates.year == 2013)
    kw = z["kw"][:, y13, :].astype(np.float32)  # (H, 365, 48)
    band = z["price"][y13]  # (365, 48)
    grp, arm = z["group"].astype(str), z["tariff"].astype(str)
    cover = (~np.isnan(kw)).mean(axis=(1, 2))
    rng = np.random.default_rng(seed)
    out = {}
    for g in (*GROUPS, "all"):
        mg = np.isin(grp, GROUPS) if g == "all" else grp == g
        tou = np.flatnonzero(mg & (arm == "ToU") & (cover > 0.9))
        std = np.flatnonzero(mg & (arm == "Std") & (cover > 0.9))
        lr = np.log(np.nanmean(kw[tou], axis=0) / np.nanmean(kw[std], axis=0))  # (365, 48)

        def effect(day_idx, b, slots):
            x, bd = lr[day_idx][:, slots], band[day_idx][:, slots]
            num = den = 0.0
            for s in range(x.shape[1]):
                e, n0 = bd[:, s] == b, bd[:, s] == 0
                if e.sum() >= 3 and n0.sum() >= 10:
                    num += e.sum() * (x[e, s].mean() - x[n0, s].mean())
                    den += e.sum()
            return float(np.expm1(num / den)) if den else float("nan")

        res = {"households_tou": int(len(tou)), "households_std": int(len(std))}
        all_days = np.arange(lr.shape[0])
        for name, b, slots in (
            ("high_price_all_day", 1, np.arange(48)),
            ("high_price_evening_17_21", 1, np.arange(34, 42)),
            ("low_price_all_day", -1, np.arange(48)),
        ):
            est = effect(all_days, b, slots)
            boot = [
                effect(rng.integers(0, len(all_days), len(all_days)), b, slots)
                for _ in range(n_boot // 10)
            ]
            lo, hi = np.nanquantile(boot, [0.025, 0.975])
            res[name] = {"change": est, "ci95": [float(lo), float(hi)]}
        out[g] = res
    out["high_price_half_hours"] = int((band == 1).sum())
    out["low_price_half_hours"] = int((band == -1).sum())
    return out


def main() -> int:
    proc = REPO / "data" / "processed"
    res: dict = {}
    z = np.load(proc / "lcl_daily.npz", allow_pickle=False)
    res["lcl_dtou_price_response"] = dtou_response(z)
    aus = json.loads((proc / "ausgrid_summary.json").read_text())
    res["ausgrid_controlled_load_share"] = {
        "homes_with_controlled_load": aus["homes_with_controlled_load"],
        "mean": aus["controlled_load_share_of_energy_mean"],
        "p10_p50_p90": aus["controlled_load_share_p10_p50_p90"],
        "by_consumption_tercile": aus["controlled_load_share_by_group"],
    }
    uci = json.loads((proc / "uci_submeter_shares.json").read_text())
    res["uci_one_french_house"] = {
        "laundry_plus_water_heater_ac_share": uci["shiftable_share_laundry_plus_water_heater"]
    }
    res["assumed_until_dec_2026"] = {"low": 0.15, "mid": 0.25, "high": 0.35}
    (proc / "real_flexibility.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
