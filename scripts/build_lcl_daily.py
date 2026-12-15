#!/usr/bin/env python3
"""Day-resolved Low Carbon London dataset (real days, not an average day).

``build_lcl_dataset.py`` (m6-t4) keeps one *mean* winter-weekday profile per household, so
every "real data" experiment before December 2026 used real average shapes with synthetic
day-to-day variation. This script keeps the measurements themselves: one half-hourly row
per household and calendar day, 1 Nov 2012 - 28 Feb 2014 (485 days x 48 half-hours), for
all 5,566 households of the trial, plus the 2013 dynamic time-of-use price of every
half-hour (the tariff the ToU arm of the trial was actually exposed to).

Output ``data/processed/lcl_daily.npz``:

    ids      (H,)        household id
    group    (H,)        low / mid / high (ACORN Adversity / Comfortable / Affluent) or "none"
    tariff   (H,)        Std | ToU   (trial arm)
    dates    (D,)        ISO dates
    kw       (H, D, 48)  float16 mean kW per half-hour, NaN = no valid reading
    price    (D, 48)     int8: 0 normal, 1 high, -1 low (2013 only; 0 elsewhere)

Slot convention as in ``build_lcl_dataset.py``: slot = 2 * hour + (minute == 30) of the
reading's time stamp.

Usage:  python scripts/build_lcl_daily.py
"""

from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
GROUP_MAP = {"Adversity": "low", "Comfortable": "mid", "Affluent": "high"}
START, END = "2012-11-01", "2014-02-28"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", default=str(REPO / "data/raw/lcl/LCL-Partitioned.zip"))
    ap.add_argument("--households", default=str(REPO / "data/raw/lcl/informations_households.csv"))
    ap.add_argument("--tariffs", default=str(REPO / "data/raw/lcl/Tariffs.xlsx"))
    ap.add_argument("--out", default=str(REPO / "data/processed/lcl_daily.npz"))
    args = ap.parse_args()

    info = pd.read_csv(args.households)
    hh_ids = info.LCLid.astype(str).to_numpy()
    hh_index = {h: i for i, h in enumerate(hh_ids)}
    group = np.array([GROUP_MAP.get(g, "none") for g in info.Acorn_grouped])
    dates = pd.date_range(START, END, freq="D")
    day_index = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(dates)}
    H, D = len(hh_ids), len(dates)
    kw = np.full((H, D, 48), np.nan, dtype=np.float16)

    zf = zipfile.ZipFile(args.zip)
    entries = [e for e in zf.infolist() if e.filename.lower().endswith(".csv")]
    rows, kept, t0 = 0, 0, time.time()
    for k, e in enumerate(entries):
        with zf.open(e) as fh:
            df = pd.read_csv(
                fh,
                header=0,
                names=["id", "tariff", "dt", "kwh"],
                dtype={"id": str, "tariff": str, "dt": str, "kwh": str},
            )
        rows += len(df)
        date = df["dt"].str.slice(0, 10)
        d = date.map(day_index)
        h = df["id"].map(hh_index)
        v = pd.to_numeric(df["kwh"], errors="coerce")
        ok = d.notna() & h.notna() & v.notna() & (v >= 0) & (v < 20)
        if ok.any():
            c = df.loc[ok, "dt"].str
            slot = c.slice(11, 13).astype(int).to_numpy() * 2 + (c.slice(14, 16) == "30").to_numpy()
            kw[h[ok].to_numpy(int), d[ok].to_numpy(int), slot] = (v[ok].to_numpy() * 2.0).astype(
                np.float16
            )
            kept += int(ok.sum())
        if k % 20 == 0:
            print(
                f"  file {k + 1}/{len(entries)} | {rows / 1e6:6.0f} M rows | {time.time() - t0:5.0f} s",
                flush=True,
            )

    tar = pd.read_excel(args.tariffs)
    tar.columns = ["dt", "band"]
    price = np.zeros((D, 48), dtype=np.int8)
    code = {"High": 1, "Low": -1, "Normal": 0}
    ts = pd.to_datetime(tar["dt"])
    di = ts.dt.strftime("%Y-%m-%d").map(day_index)
    okt = di.notna()
    price[di[okt].to_numpy(int), (ts.dt.hour * 2 + (ts.dt.minute == 30))[okt].to_numpy(int)] = (
        tar.loc[okt, "band"].map(code).to_numpy(np.int8)
    )

    valid_days = (~np.isnan(kw)).all(axis=2).sum(axis=1)
    np.savez_compressed(
        args.out,
        ids=np.asarray(hh_ids, dtype=str),
        group=group,
        tariff=np.asarray(info.stdorToU.astype(str).to_numpy(), dtype=str),
        acorn=np.asarray(info.Acorn.astype(str).to_numpy(), dtype=str),
        dates=np.array([d.strftime("%Y-%m-%d") for d in dates]),
        kw=kw,
        price=price,
    )
    print(
        f"rows read {rows:,}; readings kept {kept:,}; households {H}; days {D}; "
        f"households with >= 300 complete days: {(valid_days >= 300).sum()}; wrote {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
