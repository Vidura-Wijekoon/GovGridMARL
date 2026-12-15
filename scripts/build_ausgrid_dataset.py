#!/usr/bin/env python3
"""Day-resolved Ausgrid solar-home dataset (second real source: Australia, 300 homes).

Source: Ausgrid "Solar home electricity data", 1 July 2010 - 30 June 2013, half-hourly,
300 homes in New South Wales, Creative Commons Attribution 3.0 Australia. Ausgrid no longer
hosts the files (checked 9 Dec 2026); the copy used here is the archive kept by P. Haessig
(https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip, linked from
github.com/pierre-haessig/ausgrid-solar-data). Reference: Ratnam, Weller, Kellett, Murray,
"Residential load and rooftop PV generation: an Australian distribution network dataset",
Int. J. Sustainable Energy, 2017.

Three meter channels per home (kWh per half-hour, period ending at the column time):
  GC  general consumption
  CL  controlled load (off-peak hot water on a separately switched circuit)
  GG  gross solar generation

Why it is useful here: the controlled-load channel is a *measured* flexible load (the
utility already switches it), and the solar channel is measured rooftop generation.

Output ``data/processed/ausgrid_daily.npz``: ids, group (tercile of mean daily consumption,
a proxy - the data has no income label), dates, kw (H, D, 48) total consumption GC + CL,
cl (H, D, 48), pv (H, D, 48), capacity_kwp, plus ``ausgrid_summary.json``.

Usage:  python scripts/build_ausgrid_dataset.py
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ZIP = REPO / "data/raw/ausgrid/Ausgrid_solar_home_data.zip"
FILES = ["Solar home 2010-2011.csv", "Solar home 2011-2012.csv", "Solar home 2012-2013.csv"]


def main() -> int:
    zf = zipfile.ZipFile(ZIP)
    dates = pd.date_range("2010-07-01", "2013-06-30", freq="D")
    day_index = {d: i for i, d in enumerate(dates)}
    H, D = 300, len(dates)
    chan = {c: np.full((H, D, 48), np.nan, dtype=np.float32) for c in ("GC", "CL", "GG")}
    cap = np.zeros(H)
    for name in FILES:
        with zf.open(name) as fh:
            df = pd.read_csv(fh, skiprows=1)
        df = df.rename(columns={"Consumption Category": "cat"})
        tcols = [c for c in df.columns if ":" in str(c)]
        assert len(tcols) == 48, (name, len(tcols))
        d = pd.to_datetime(df["date"], dayfirst=True, format="mixed")
        di = d.map(day_index)
        ok = di.notna()
        df, di = df.loc[ok], di.loc[ok].astype(int)
        h = df["Customer"].to_numpy(int) - 1
        cap[h] = df["Generator Capacity"].to_numpy(float)
        vals = df[tcols].to_numpy(np.float32) * 2.0  # kWh per half-hour -> kW
        for c in chan:
            m = (df["cat"] == c).to_numpy()
            chan[c][h[m], di.to_numpy()[m]] = vals[m]
        print(f"  {name}: {len(df):,} rows, {d.min().date()} .. {d.max().date()}", flush=True)

    gc, cl, gg = chan["GC"], chan["CL"], chan["GG"]
    has_cl = ~np.isnan(cl).all(axis=(1, 2))
    cl0 = np.where(np.isnan(cl), 0.0, cl)  # homes without a controlled-load meter
    kw = gc + cl0
    daily = np.nanmean(kw, axis=(1, 2)) * 24.0
    terc = np.quantile(daily, [1 / 3, 2 / 3])
    group = np.where(daily <= terc[0], "low", np.where(daily <= terc[1], "mid", "high"))
    np.savez_compressed(
        REPO / "data/processed/ausgrid_daily.npz",
        ids=np.array([f"AUS{i + 1:03d}" for i in range(H)]),
        group=group,
        dates=np.array([x.strftime("%Y-%m-%d") for x in dates]),
        kw=kw.astype(np.float16),
        cl=cl0.astype(np.float16),
        pv=np.where(np.isnan(gg), 0.0, gg).astype(np.float16),
        capacity_kwp=cap,
        has_cl=has_cl,
    )
    # how much of a home's energy is the separately switched (flexible) hot-water circuit
    e_tot = np.nansum(kw, axis=(1, 2))
    e_cl = np.nansum(cl0, axis=(1, 2))
    share = e_cl[has_cl] / e_tot[has_cl]
    winter = np.isin(dates.month, (6, 7, 8))
    slot_cl = np.nanmean(cl0[has_cl][:, winter], axis=(0, 1))
    slot_all = np.nanmean(kw[has_cl][:, winter], axis=(0, 1))
    summ = {
        "homes": H,
        "days": D,
        "complete_home_days_pct": float((~np.isnan(gc).any(axis=2)).mean() * 100),
        "homes_with_controlled_load": int(has_cl.sum()),
        "daily_kwh_mean": float(daily.mean()),
        "daily_kwh_by_group": {g: float(daily[group == g].mean()) for g in ("low", "mid", "high")},
        "controlled_load_share_of_energy_mean": float(share.mean()),
        "controlled_load_share_p10_p50_p90": [
            float(x) for x in np.quantile(share, [0.1, 0.5, 0.9])
        ],
        "controlled_load_share_by_group": {
            g: float(share[group[has_cl] == g].mean()) for g in ("low", "mid", "high")
        },
        "winter_evening_17_21_cl_share": float(slot_cl[34:42].sum() / slot_all[34:42].sum()),
        "winter_cl_peak_slot_hour": float(slot_cl.argmax() / 2.0),
        "pv_capacity_kwp_mean": float(cap.mean()),
        "pv_daily_kwh_mean": float(np.nanmean(gg) * 24.0),
    }
    (REPO / "data/processed/ausgrid_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
