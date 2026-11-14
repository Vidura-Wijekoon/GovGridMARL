#!/usr/bin/env python3
"""Build household profiles from the Low Carbon London smart-meter trial (m6-t4, real data).

Source (CC BY 4.0, UK Power Networks / London Datastore):
  "SmartMeter Energy Consumption Data in London Households" -
  https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households
  ``Partitioned LCL Data.zip`` (796 MB; 168 CSVs, 8.5 GB): 5,567 London households,
  half-hourly kWh, Nov 2011 - Feb 2014, with the tariff arm (``stdorToU``).
  The CACI ACORN group of each household (``Acorn_grouped``: Affluent / Comfortable /
  Adversity) is in ``informations_households.csv`` of the Kaggle edition of the same
  trial ("Smart meters in London", J.-M. Daignan); two independent public mirrors of
  that table were compared byte-for-byte before use (5,566 rows).

Why this dataset: it is the only open residential set that has (a) thousands of homes,
(b) a socio-economic label per home and (c) half-hourly resolution - exactly the three
things the environment's income-stratified household clusters need. UK-DALE / REDD have
5-6 homes without income labels (docs/data/datasets.md).

What the script does (streaming, never extracts the CSV to disk):
  1. streams the 168 CSVs out of the zip (never extracted to disk) and joins the ACORN table;
  2. keeps 2013 winter weekdays (Jan, Feb, Nov, Dec; Mon-Fri) - the peak season;
  3. accumulates, per household, the mean half-hourly kWh profile, the day-to-day
     dispersion of daily energy, and the number of valid days;
  4. writes ``data/processed/lcl_profiles.npz`` (profiles in kW, 48 half-hours) and
     ``data/processed/lcl_summary.csv`` (per ACORN group statistics used in the thesis).

Usage:  python scripts/build_lcl_dataset.py [--zip data/raw/lcl/LCL-FullData.zip]
"""

from __future__ import annotations

import argparse
import io
import struct
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
WINTER = {"01", "02", "11", "12"}
GROUP_MAP = {"Adversity": "low", "Comfortable": "mid", "Affluent": "high"}


class Deflate64Entry(io.RawIOBase):
    """Read-only stream over the first entry of a zip compressed with Deflate64 (method 9).

    Python's ``zipfile``, bsdtar and .NET cannot decode method 9; ``inflate64`` can, so the
    raw compressed bytes of the entry are located from the local file header and fed to it.
    """

    def __init__(self, path: str, chunk: int = 1 << 22):
        import inflate64

        info = zipfile.ZipFile(path).infolist()[0]
        self._fh = open(path, "rb")
        self._fh.seek(info.header_offset)
        hdr = self._fh.read(30)
        n_name, n_extra = struct.unpack("<HH", hdr[26:30])
        self._fh.seek(info.header_offset + 30 + n_name + n_extra)
        self._left = info.compress_size
        self._inf = inflate64.Inflater()
        self._buf = b""
        self._chunk = chunk

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        while not self._buf and self._left > 0:
            raw = self._fh.read(min(self._chunk, self._left))
            self._left -= len(raw)
            self._buf = self._inf.inflate(raw)
        n = min(len(b), len(self._buf))
        b[:n] = self._buf[:n]
        self._buf = self._buf[n:]
        return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", default=str(REPO / "data/raw/lcl/LCL-Partitioned.zip"))
    ap.add_argument("--households", default=str(REPO / "data/raw/lcl/informations_households.csv"))
    ap.add_argument("--year", default="2013")
    ap.add_argument("--min-days", type=int, default=40)
    args = ap.parse_args()
    out_dir = REPO / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    info = pd.read_csv(args.households)
    info = info[info.Acorn_grouped.isin(GROUP_MAP)]
    label = {r.LCLid: (r.stdorToU, r.Acorn, r.Acorn_grouped) for r in info.itertuples()}
    zf = zipfile.ZipFile(args.zip)
    entries = [e for e in zf.infolist() if e.filename.lower().endswith(".csv")]

    def chunks():
        for e in entries:
            with zf.open(e) as fh:
                yield from pd.read_csv(
                    fh,
                    chunksize=2_000_000,
                    header=0,
                    names=["id", "tariff", "dt", "kwh"],
                    dtype={"id": str, "tariff": str, "dt": str, "kwh": str},
                )

    reader = chunks()
    sum_hh: dict[str, np.ndarray] = {}
    cnt_hh: dict[str, np.ndarray] = {}
    daily: dict[str, dict[str, float]] = {}
    meta: dict[str, tuple[str, str, str]] = {}
    weekday_cache: dict[str, bool] = {}
    rows, t0 = 0, time.time()
    for chunk in reader:
        rows += len(chunk)
        dt = chunk["dt"].str
        m = (dt.slice(0, 4) == args.year) & dt.slice(5, 7).isin(WINTER)
        c = chunk.loc[m]
        if c.empty:
            continue
        date = c["dt"].str.slice(0, 10)
        for d in date.unique():
            if d not in weekday_cache:
                weekday_cache[d] = pd.Timestamp(d).dayofweek < 5
        wk = date.map(weekday_cache).astype(bool)
        c, date = c.loc[wk], date.loc[wk]
        kwh = pd.to_numeric(c["kwh"], errors="coerce")
        ok = kwh.notna() & (kwh >= 0) & (kwh < 20)
        c, date, kwh = c.loc[ok], date.loc[ok], kwh.loc[ok]
        slot = (
            c["dt"].str.slice(11, 13).astype(int) * 2 + (c["dt"].str.slice(14, 16) == "30")
        ).values
        ids = c["id"].astype(str).values
        df = pd.DataFrame({"id": ids, "slot": slot, "kwh": kwh.values, "date": date.values})
        g = df.groupby(["id", "slot"], sort=False)["kwh"].agg(["sum", "count"])
        for (hid, sl), r in g.iterrows():
            if hid not in sum_hh:
                sum_hh[hid] = np.zeros(48)
                cnt_hh[hid] = np.zeros(48)
            sum_hh[hid][sl] += r["sum"]
            cnt_hh[hid][sl] += r["count"]
        dd = df.groupby(["id", "date"], sort=False)["kwh"].sum()
        for (hid, d), v in dd.items():
            daily.setdefault(hid, {})
            daily[hid][d] = daily[hid].get(d, 0.0) + float(v)
        for hid in pd.unique(ids):
            if hid in label:
                meta.setdefault(hid, label[hid])
        if rows % 20_000_000 < 4_000_000:
            print(
                f"  {rows / 1e6:6.0f} M rows | {len(sum_hh)} households | {time.time() - t0:5.0f} s",
                flush=True,
            )

    ids, prof, grp, acorn, tariff, ndays, cv = [], [], [], [], [], [], []
    for hid, s in sum_hh.items():
        c = cnt_hh[hid]
        d = np.asarray(list(daily[hid].values()))
        if hid not in meta:
            continue
        g = meta[hid][2]
        if c.min() < args.min_days or g not in GROUP_MAP or d.mean() <= 0.5:
            continue
        ids.append(hid)
        prof.append(s / c * 2.0)  # kWh per half hour -> kW
        grp.append(GROUP_MAP[g])
        acorn.append(meta[hid][1])
        tariff.append(meta[hid][0])
        ndays.append(int(c.min()))
        cv.append(float(d.std() / d.mean()))
    prof = np.asarray(prof)
    np.savez_compressed(
        out_dir / "lcl_profiles.npz",
        ids=np.asarray(ids),
        profile_kw=prof.astype(np.float32),
        group=np.asarray(grp),
        acorn=np.asarray(acorn),
        tariff=np.asarray(tariff),
        n_days=np.asarray(ndays),
        daily_cv=np.asarray(cv, dtype=np.float32),
    )
    df = pd.DataFrame(
        {
            "group": grp,
            "tariff": tariff,
            "daily_kwh": prof.sum(axis=1) / 2.0,
            "peak_kw": prof.max(axis=1),
            "peak_hour": prof.argmax(axis=1) / 2.0,
            "daily_cv": cv,
        }
    )
    df["load_factor"] = df.daily_kwh / 24.0 / df.peak_kw
    summ = df.groupby("group").agg(
        households=("daily_kwh", "size"),
        daily_kwh_mean=("daily_kwh", "mean"),
        daily_kwh_median=("daily_kwh", "median"),
        daily_kwh_p10=("daily_kwh", lambda x: x.quantile(0.1)),
        daily_kwh_p90=("daily_kwh", lambda x: x.quantile(0.9)),
        peak_hour_median=("peak_hour", "median"),
        load_factor_mean=("load_factor", "mean"),
        daily_cv_mean=("daily_cv", "mean"),
    )
    agg = {}
    for g in ("low", "mid", "high"):
        a = prof[np.asarray(grp) == g].mean(axis=0)
        agg[g] = (a.argmax() / 2.0, a.max(), a.mean() / a.max())
    summ["aggregate_peak_hour"] = [agg[g][0] for g in summ.index]
    summ["aggregate_peak_kw"] = [agg[g][1] for g in summ.index]
    summ["aggregate_load_factor"] = [agg[g][2] for g in summ.index]
    summ.to_csv(out_dir / "lcl_summary.csv")
    print(summ.round(3).to_string())
    print(f"rows read {rows:,}; households kept {len(ids)}; wrote {out_dir / 'lcl_profiles.npz'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
