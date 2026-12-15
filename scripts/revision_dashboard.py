#!/usr/bin/env python3
"""Live status page for the December 2026 revision (feeder, real days, new baselines).

    python scripts/revision_dashboard.py            # http://127.0.0.1:8765, refreshes every 30 s
    python scripts/revision_dashboard.py --once     # write results/revision_dashboard.html
    python scripts/revision_dashboard.py --tests    # run the test suite first and record the result

The same server shows the grid replay at http://127.0.0.1:8765/grid (scripts/grid_replay_page.py).

Everything on the page is read from files on disk at the moment of the request: training
logs (``results/logs_feeder``), run folders (``results/runs_feeder``), benchmark tables
(``results/tables``) and processed data (``data/processed``). Nothing is sent anywhere.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOGS = REPO / "results" / "logs_feeder"
RUNS = REPO / "results" / "runs_feeder"
LOGS_GAP = REPO / "results" / "logs_gap"
RUNS_GAP = REPO / "results" / "runs_gap"
LOGS_DEC = REPO / "results" / "logs_dec"
RUNS_DEC = REPO / "results" / "runs_dec"
TABLES = REPO / "results" / "tables"
PROC = REPO / "data" / "processed"
TEST_FILE = LOGS / "pytest_last.json"
SEEDS_WANTED = 10

LEARNERS = {  # log prefix -> (label, run folder pattern)
    "mask": ("MAPPO + shield", "mappo/seed{s}_mask"),
    "gridmask": ("Constrained MAPPO + shield", "mappo_lagrangian/seed{s}_gridmask"),
    "ippo_mask": ("IPPO + shield", "ippo/seed{s}_mask"),
}
GAP_LEARNERS = {  # the three experiments on the gap to the fixed timetable
    "long": ("1 · Longer training (400k more steps)", "mappo/seed{s}_long"),
    "sep": ("2 · One network per agent", "mappo/seed{s}_sep"),
    "peakonly": ("3a · Reward: peak term only", "mappo/seed{s}_peakonly"),
    "runmax": ("3b · Reward: the day's actual peak", "mappo/seed{s}_runmax"),
    "sep_runmax": ("2 + 3b · Both changes", "mappo/seed{s}_sep_runmax"),
    "runmax_g1": ("3c · Daily-peak reward, no discounting", "mappo/seed{s}_runmax_g1"),
}
DEC_LEARNERS = {  # evidence batch of 10 December: corrected (daily-peak) reward
    "runmax": ("MAPPO, shared network", "mappo/seed{s}_runmax"),
    "sep_runmax": ("MAPPO, one network per agent", "mappo/seed{s}_sep_runmax"),
    "ippo_runmax": ("IPPO (no shared critic)", "ippo/seed{s}_runmax"),
    "gridrunmax": ("Constrained MAPPO (voltage)", "mappo_lagrangian/seed{s}_gridrunmax"),
    "runmax_fair": ("MAPPO + fairness term", "mappo/seed{s}_runmax_fair"),
    "runmax_c10": ("MAPPO + curtailment cost 0.10", "mappo/seed{s}_runmax_c10"),
    "runmax_c03": ("MAPPO + curtailment cost 0.03", "mappo/seed{s}_runmax_c03"),
    "cen_ippo": ("Privacy reference: centralised IPPO", "ippo/seed{s}_cen_ippo"),
    "fed": ("Federated averaging", "ippo_fed/seed{s}_fed"),
    "fed_dp_e1": ("Federated + privacy, epsilon 1", "ippo_fed/seed{s}_fed_dp_e1"),
}
DEC_METHODS = {
    "none": "No control",
    "rule_mask": "Rule + shield",
    "schedule": "Best fixed timetable",
    "oracle_peak": "Optimum, peak only",
    "oracle_grid": "Optimum, voltage first",
    "mappo_runmax": "MAPPO, shared network",
    "mappo_sep_runmax": "MAPPO, one network per agent",
    "ippo_runmax": "IPPO (no shared critic)",
    "mappo_lagrangian_gridrunmax": "Constrained MAPPO (voltage)",
    "mappo_runmax_fair": "MAPPO + fairness term",
    "mappo_runmax_c10": "MAPPO + curtailment cost 0.10",
    "mappo_runmax_c03": "MAPPO + curtailment cost 0.03",
    "ippo_cen_ippo": "Privacy reference: centralised IPPO",
    "ippo_fed_fed": "Federated averaging",
    "ippo_fed_fed_dp_e1": "Federated + privacy, epsilon 1",
}
DEC_SETS = [  # (table tag, title, note)
    ("dec", "London validation days", "36 weekdays; used to choose the reward"),
    ("dec_weekend", "London weekend days", "14 days never used before; unseen homes"),
    ("dec_trainwin", "London, the other winter", "unseen homes on the days of the training winter"),
    ("dec_ausgrid66", "Australian homes", "all 66 validation days; no retraining"),
]
METHODS = {
    "none": "No control",
    "rule": "Hand-written rule",
    "rule_mask": "Rule + shield",
    "schedule": "Best fixed timetable",
    "oracle_peak": "Optimum, peak only",
    "oracle_grid": "Optimum, voltage first",
    "mappo_mask": "MAPPO + shield",
    "mappo_lagrangian_gridmask": "Constrained MAPPO + shield",
    "ippo_mask": "IPPO + shield",
    "mappo_long": "1 · Longer training",
    "mappo_sep": "2 · One network per agent",
    "mappo_peakonly": "3a · Peak term only",
    "mappo_runmax": "3b · Daily-peak reward",
    "mappo_sep_runmax": "2 + 3b · Both changes",
    "mappo_runmax_g1": "3c · Daily-peak reward, no discounting",
}
ORDER = list(METHODS)


# ------------------------------------------------------------------ reading state
def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        with open(path, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    except Exception:
        return []


def fnum(x, default=float("nan")):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def training_runs(
    logs: Path = LOGS, runs_dir: Path = RUNS, learners: dict | None = None
) -> list[dict]:
    learners = LEARNERS if learners is None else learners
    runs = []
    for log in sorted(logs.glob("*_s[0-9]*.log")):
        m = re.match(r"(.+)_s(\d+)\.log$", log.name)
        if not m or m.group(1) not in learners:
            continue
        key, seed = m.group(1), int(m.group(2))
        label, pat = learners[key]
        text = log.read_text(encoding="utf-8", errors="replace")
        upd = re.findall(
            r"upd\s+(\d+)/(\d+) \| steps\s+(\d+) .*?peak ([-\d.]+)%.*?viol ([\d.]+).*?\| (\d+) steps/s",
            text,
        )
        done = re.search(r"Done in ([\d.]+)s", text)
        failed = "Traceback" in text and not done
        run_dir = runs_dir / pat.format(s=seed)
        ev = read_csv(run_dir / "eval.csv")
        cur, total, steps, peak, viol, sps = (0, 0, 0, float("nan"), float("nan"), 0.0)
        if upd:
            u = upd[-1]
            cur, total, steps, peak, viol = (
                int(u[0]),
                int(u[1]),
                int(u[2]),
                float(u[3]),
                float(u[4]),
            )
            sps = sum(float(x[5]) for x in upd[-5:]) / len(upd[-5:])
        steps_total = steps / cur * total if cur else 0
        eta = (steps_total - steps) / sps if sps > 0 and not done else 0.0
        age = time.time() - log.stat().st_mtime
        status = "done" if done else "failed" if failed else "stalled" if age > 600 else "running"
        runs.append(
            {
                "key": key,
                "label": label,
                "seed": seed,
                "update": cur,
                "updates": total,
                "steps": steps,
                "steps_total": int(steps_total),
                "sps": sps,
                "eta_s": eta,
                "train_peak": peak,
                "train_viol": viol,
                "status": status,
                "eval": [
                    (
                        fnum(r["timesteps"]),
                        fnum(r["eval_peak_reduction_pct"]),
                        fnum(r["eval_violation_rate"]),
                    )
                    for r in ev
                ],
                "wall_s": float(done.group(1)) if done else None,
            }
        )
    return runs


def benchmark(
    prefix: str = "feeder_benchmark_val",
    names: tuple[str, ...] = ("baselines", "learners", "gap"),
    labels: dict | None = None,
) -> tuple[list[dict], dict]:
    """Per-method means over days (and seeds) from the per-day benchmark tables."""
    rows, seen = [], set()
    for name in names:
        for r in read_csv(TABLES / f"{prefix}_{name}.csv"):
            k = (r["method"], r["seed"], r["day"])
            if k not in seen:
                seen.add(k)
                rows.append(r)
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["method"], []).append(r)
    out = []
    for mth, rs in by.items():
        days = {r["day"] for r in rs}
        seeds = {r["seed"] for r in rs}
        mean = lambda c: sum(fnum(r[c], 0.0) for r in rs) / len(rs)  # noqa: E731
        out.append(
            {
                "method": mth,
                "label": (labels or METHODS).get(mth, mth),
                "days": len(days),
                "seeds": len(seeds),
                "peak": mean("peak_reduction_pct"),
                "uv": mean("undervoltage_steps"),
                "comfort": mean("comfort_steps"),
                "jain": mean("jain_frac"),
                "clean_days": 100 * sum(fnum(r["undervoltage_steps"]) == 0 for r in rs) / len(rs),
            }
        )
    order = list(labels) if labels else ORDER
    if labels:
        out = [r for r in out if r["method"] in labels]
    out.sort(key=lambda r: order.index(r["method"]) if r["method"] in order else 99)
    log = LOGS / "bench_val_baselines.log"
    prog = {"days_done": 0}
    if log.exists():
        prog["days_done"] = len(
            re.findall(r"^day\s+\d+", log.read_text(errors="replace"), flags=re.M)
        )
    return out, prog


def checklist(
    runs: list[dict],
    bench: list[dict],
    prog: dict,
    gap: list[dict] | None = None,
    ev: list[dict] | None = None,
) -> list[dict]:
    def item(name, state, detail):
        return {"name": name, "state": state, "detail": detail}

    def exists(p):
        return (REPO / p).exists()

    done_runs = sum(r["status"] == "done" for r in runs)
    methods = {b["method"] for b in bench}
    seeds = max(
        [sum(1 for r in runs if r["key"] == k and r["status"] == "done") for k in LEARNERS] or [0]
    )
    ev = ev or []
    main = ("runmax", "sep_runmax", "ippo_runmax", "gridrunmax")
    ev_seeds = min(
        [sum(1 for r in ev if r["key"] == k and r["status"] == "done") for k in main] or [0]
    )
    seeds = max(seeds, ev_seeds)
    ev_done = sum(r["status"] == "done" for r in ev)
    tests = json.loads(TEST_FILE.read_text()) if TEST_FILE.exists() else None
    aus = bool(read_csv(TABLES / "feeder_benchmark_val_ausgrid.csv"))
    items = [
        item(
            "London data, every real day",
            "done" if exists("data/processed/lcl_daily.npz") else "todo",
            "5,566 households × 485 days × 48 half-hours",
        ),
        item(
            "Ausgrid data (Australia)",
            "done" if exists("data/processed/ausgrid_daily.npz") else "todo",
            "300 homes, consumption, hot-water circuit, solar",
        ),
        item(
            "Measured flexibility",
            "done" if exists("data/processed/real_flexibility.json") else "todo",
            "price response by income group; hot-water share",
        ),
        item(
            "Upper bound, original 14-bus setting",
            "done" if exists("results/tables/revision_ieee14_bound.csv") else "todo",
            "20 protocol days, synthetic and London homes",
        ),
        item(
            "Baselines and optimum on validation days",
            "done" if "oracle_grid" in methods else "running" if prog["days_done"] else "todo",
            f"{prog['days_done']} of 36 days computed"
            if "oracle_grid" not in methods
            else "36 days, unseen homes",
        ),
        item(
            "Flexibility scenarios on the feeder",
            "done" if exists("results/tables/revision_flex_scenarios.csv") else "running",
            "assumed, appliance-measured, behavioural",
        ),
        item(
            "Training on the feeder, 3 seeds",
            "done" if done_runs >= 9 else "running" if runs else "todo",
            f"{done_runs} of {max(9, len(runs))} runs finished",
        ),
        item(
            "Learners on validation homes and days",
            "done" if any(m in methods for m in ("mappo_mask", "ippo_mask")) else "todo",
            "unseen households, unseen days",
        ),
        item(
            "Transfer to Australian homes",
            "done" if aus else "todo",
            "London-trained policies, Ausgrid validation days",
        ),
        item(
            "Explain the gap to the fixed timetable",
            "done"
            if "mappo_runmax" in methods
            else "failed"
            if gap and any(r["status"] == "failed" for r in gap)
            else "running"
            if gap
            else "todo",
            f"{sum(r['status'] == 'done' for r in gap)} of {len(gap)} diagnostic runs finished"
            if gap
            else "longer training; one network per agent; same objective as the timetable",
        ),
        item(
            "Evidence batch on the corrected reward",
            "done"
            if ev and ev_done == len(ev)
            else "failed"
            if any(r["status"] == "failed" for r in ev)
            else "running"
            if ev
            else "todo",
            f"{ev_done} of {len(ev)} runs finished: learner comparison, fairness, curtailment cost, privacy"
            if ev
            else "learner comparison, fairness, safety, privacy on the feeder",
        ),
        item(
            "Check on days never used for design choices",
            "done" if (TABLES / "feeder_benchmark_val_dec_weekend.csv").exists() else "todo",
            "weekend days and the other winter, unseen homes",
        ),
        item(
            f"{SEEDS_WANTED} seeds per learner",
            "done" if seeds >= SEEDS_WANTED else "todo",
            f"{seeds} of {SEEDS_WANTED} seeds trained",
        ),
        item(
            "Learner from another family", "todo", "value-based or off-policy baseline, not started"
        ),
        item(
            "Device models (water heater, car)", "todo", "physical flexibility model, not started"
        ),
        item(
            "Privacy and explanation chapters on the feeder",
            "todo",
            "Months 7 and 8 were run on the 14-bus setting only",
        ),
        item("Locked test split", "locked", "Jan to Feb 2014, opened once for the final table"),
    ]
    if tests:
        ok = (
            tests.get("failed", 0) == 0
            and tests.get("error", 0) == 0
            and tests.get("passed", 0) > 0
        )
        items.append(
            item(
                "Automated tests",
                "done" if ok else "failed",
                f"{tests.get('passed', 0)} passed, {tests.get('failed', 0)} failed, "
                f"{tests.get('skipped', 0)} skipped ({tests.get('when', '')})",
            )
        )
    else:
        items.append(item("Automated tests", "todo", "run with --tests to record the result"))
    return items


def data_status() -> list[tuple[str, str, str]]:
    rows = []
    for name, f in (
        ("London, real days", "lcl_daily.npz"),
        ("London, mean day (legacy)", "lcl_profiles.npz"),
        ("Ausgrid, real days", "ausgrid_daily.npz"),
        ("Measured flexibility", "real_flexibility.json"),
    ):
        p = PROC / f
        size = p.stat().st_size if p.exists() else -1
        rows.append(
            (
                name,
                f,
                "missing"
                if size < 0
                else f"{size / 1e6:.1f} MB"
                if size > 1e5
                else f"{size / 1e3:.1f} KB",
            )
        )
    return rows


def run_tests() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:warnings", "-o", "addopts="],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    res = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|skipped|error)", tail)}
    res["when"] = time.strftime("%d %b %H:%M")
    res["line"] = tail
    TEST_FILE.write_text(json.dumps(res))
    print(tail)


# ------------------------------------------------------------------ drawing
SERIES = ["var(--s1)", "var(--s2)", "var(--s3)"]
STATE = {
    "done": ("✓", "Done", "good"),
    "running": ("●", "Running", "info"),
    "todo": ("○", "Not started", "mute"),
    "failed": ("✕", "Failed", "crit"),
    "stalled": ("!", "No output for 10 min", "warn"),
    "locked": ("■", "Locked", "mute"),
}


def chip(state: str) -> str:
    icon, word, cls = STATE[state]
    return f'<span class="chip {cls}"><i>{icon}</i>{word}</span>'


def fmt_eta(s: float) -> str:
    if s <= 0:
        return "–"
    return (
        f"{int(s // 3600)} h {int(s % 3600 // 60):02d} min" if s >= 3600 else f"{int(s // 60)} min"
    )


def nice_max(v: float) -> float:
    for step in (1, 2, 5, 10, 20, 50):
        if v <= step * 4:
            return step * 4
    return v


def line_chart(title: str, runs: list[dict], cid: str, ymax: float) -> str:
    W, H, L, R, T, B = 420, 230, 40, 64, 14, 30
    series = [(r["seed"], [(x, y) for x, y, _ in r["eval"] if y == y]) for r in runs]
    series = [(s, p) for s, p in series if p]
    xmax = max([r["steps_total"] for r in runs] + [1])
    px = lambda x: L + (W - L - R) * x / xmax  # noqa: E731
    py = lambda y: T + (H - T - B) * (1 - max(0.0, y) / ymax)  # noqa: E731
    g = [
        f'<svg viewBox="0 0 {W} {H}" class="chart" data-chart="{cid}" role="img" aria-label="{html.escape(title)}">'
    ]
    for k in range(5):
        y = ymax * k / 4
        g.append(
            f'<line class="grid" x1="{L}" x2="{W - R}" y1="{py(y):.1f}" y2="{py(y):.1f}"/>'
            f'<text class="tick" x="{L - 6}" y="{py(y) + 4:.1f}" text-anchor="end">{y:g}</text>'
        )
    for k in range(3):
        x = xmax * k / 2
        g.append(
            f'<text class="tick" x="{px(x):.1f}" y="{H - 10}" text-anchor="middle">{x / 1000:.0f}K</text>'
        )
    g.append(f'<line class="axis" x1="{L}" x2="{W - R}" y1="{py(0):.1f}" y2="{py(0):.1f}"/>')
    ends = []
    for i, (seed, pts) in enumerate(series):
        d = " ".join(
            f"{'M' if j == 0 else 'L'}{px(x):.1f},{py(y):.1f}" for j, (x, y) in enumerate(pts)
        )
        g.append(
            f'<path d="{d}" fill="none" stroke="{SERIES[i % 3]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        )
        ends.append((py(pts[-1][1]), px(pts[-1][0]), i, seed, pts[-1][1]))
    ends.sort()
    last = -99.0
    for y, x, i, _seed, v in ends:  # end dots and direct labels, nudged apart
        ly = max(y, last + 13)
        last = ly
        g.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{SERIES[i % 3]}" stroke="var(--surface)" stroke-width="2"/>'
            f'<text class="lab" x="{x + 8:.1f}" y="{ly + 4:.1f}">{v:.1f}</text>'
        )
    if not series:
        g.append(
            f'<text class="tick" x="{(L + W - R) / 2}" y="{H / 2}" text-anchor="middle">no evaluation yet</text>'
        )
    g.append(f'<line class="cross" y1="{T}" y2="{H - B}" x1="0" x2="0" visibility="hidden"/>')
    g.append(
        f'<rect class="hit" x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}" fill="transparent"/></svg>'
    )
    legend = "".join(
        f'<span><i style="background:{SERIES[i % 3]}"></i>seed {s}</span>'
        for i, (s, _) in enumerate(series)
    )
    data = json.dumps(
        {
            "x0": L,
            "x1": W - R,
            "xmax": xmax,
            "series": [{"name": f"seed {s}", "pts": p} for s, p in series],
        }
    )
    return (
        f"<figure><figcaption><b>{html.escape(title)}</b><small>Peak reduction in the in-training check, %, "
        f'against environment steps</small></figcaption><div class="legend">{legend}</div>'
        f'{"".join(g)}<script type="application/json" id="d-{cid}">{data}</script></figure>'
    )


def bar_chart(
    title: str, sub: str, rows: list[tuple[str, float, str]], unit: str, vmax: float | None = None
) -> str:
    if not rows:
        return f'<figure><figcaption><b>{title}</b><small>{sub}</small></figcaption><p class="empty">No table yet.</p></figure>'
    vmax = vmax or nice_max(max(v for _, v, _ in rows) or 1)
    out = [f'<figure><figcaption><b>{title}</b><small>{sub}</small></figcaption><div class="bars">']
    for label, v, tip in rows:
        w = 100 * max(0.0, v) / vmax
        out.append(
            f'<div class="brow" title="{html.escape(tip)}"><span class="bl">{html.escape(label)}</span>'
            f'<span class="bt"><i style="width:{w:.2f}%"></i></span><span class="bv">{v:.1f}{unit}</span></div>'
        )
    out.append("</div></figure>")
    return "".join(out)


CSS = """
:root{color-scheme:light;--page:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;
--border:rgba(11,11,11,.10);--s1:#257de0;--s2:#f47230;--s3:#00b894;--good:#0aac23;--warn:#fbb315;--crit:#dc3c3d;--goodink:#006c10}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;
--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--s1:#338ced;--s2:#e76624;--s3:#00a888;--goodink:#53c556}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1320px;margin:0 auto;padding:28px 28px 60px}h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:34px 0 12px}
.sub{color:var(--ink2);margin:0}a{color:var(--s1)}.tiles{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin-top:20px}
.tile,.card,figure{background:var(--surface);border:1px solid var(--border);border-radius:8px}
.tile{padding:14px 16px}.tile b{display:block;font-size:30px;font-weight:600;line-height:1.15}.tile span{color:var(--ink2);font-size:13px}
.tile small{display:block;color:var(--ink2);font-size:12px;margin-top:2px}
.card{padding:6px 16px 10px;overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}
th{text-align:left;color:var(--ink2);font-weight:500;font-size:12.5px;padding:8px 10px 6px;border-bottom:1px solid var(--axis)}
td{padding:7px 10px;border-bottom:1px solid var(--grid);vertical-align:middle}tr:last-child td{border-bottom:0}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.prog{display:inline-block;width:150px;height:8px;background:var(--grid);border-radius:4px;vertical-align:middle;margin-right:8px}
.prog i{display:block;height:8px;background:var(--s1);border-radius:4px}
.chip{display:inline-flex;align-items:center;gap:6px;font-size:13px;white-space:nowrap}.chip i{font-style:normal;font-weight:700;width:14px;text-align:center}
.chip.good i{color:var(--good)}.chip.info i{color:var(--s1)}.chip.warn i{color:var(--warn)}.chip.crit i{color:var(--crit)}.chip.mute i{color:var(--ink2)}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
figure{margin:0;padding:14px 16px 10px;position:relative}figcaption b{display:block;font-size:14.5px}figcaption small{color:var(--ink2);font-size:12.5px}
.legend{display:flex;gap:14px;font-size:12.5px;color:var(--ink2);margin:8px 0 2px}.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}
.chart{width:100%;height:auto;display:block}.grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--axis);stroke-width:1}
.tick{fill:var(--ink2);font-size:11px;font-variant-numeric:tabular-nums}.lab{fill:var(--ink);font-size:11.5px;font-weight:600}
.cross{stroke:var(--axis);stroke-width:1}.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--border);
border-radius:6px;padding:6px 9px;font-size:12.5px;box-shadow:0 2px 8px rgba(0,0,0,.12);white-space:nowrap;display:none}
.tip i{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:6px}
.bars{margin-top:10px}.brow{display:grid;grid-template-columns:210px 1fr 62px;gap:10px;align-items:center;padding:5px 0}
.brow:hover{background:color-mix(in srgb,var(--grid) 45%,transparent)}.bl{font-size:13.5px}.bt{height:18px;border-left:1px solid var(--axis)}
.bt i{display:block;height:18px;background:var(--s1);border-radius:0 4px 4px 0;min-width:1px}.bv{font-size:13.5px;font-weight:600;font-variant-numeric:tabular-nums}
.empty{color:var(--ink2);font-size:13.5px}.list td:first-child{width:190px}.foot{color:var(--ink2);font-size:12.5px;margin-top:26px}
details{margin-top:10px}summary{cursor:pointer;color:var(--ink2);font-size:13px}
@media (max-width:1000px){.tiles{grid-template-columns:repeat(2,1fr)}.grid3,.grid2{grid-template-columns:1fr}}
"""

JS = """
document.querySelectorAll('svg[data-chart]').forEach(svg=>{
  const d=JSON.parse(document.getElementById('d-'+svg.dataset.chart).textContent);
  const fig=svg.closest('figure'),tip=document.createElement('div');tip.className='tip';fig.appendChild(tip);
  const cross=svg.querySelector('.cross'),hit=svg.querySelector('.hit');
  const cols=['var(--s1)','var(--s2)','var(--s3)'];
  hit.addEventListener('mousemove',e=>{
    const r=svg.getBoundingClientRect(),vb=svg.viewBox.baseVal,x=(e.clientX-r.left)/r.width*vb.width;
    const steps=(x-d.x0)/(d.x1-d.x0)*d.xmax;let best=null;
    d.series.forEach(s=>s.pts.forEach(p=>{if(best===null||Math.abs(p[0]-steps)<Math.abs(best-steps))best=p[0]}));
    if(best===null)return;const cx=d.x0+(d.x1-d.x0)*best/d.xmax;
    cross.setAttribute('x1',cx);cross.setAttribute('x2',cx);cross.setAttribute('visibility','visible');
    tip.innerHTML='<b>'+Math.round(best/1000)+'K steps</b><br>'+d.series.map((s,i)=>{const p=s.pts.find(q=>q[0]===best);
      return p?'<i style="background:'+cols[i%3]+'"></i>'+s.name+': '+p[1].toFixed(1)+' %':''}).filter(Boolean).join('<br>');
    tip.style.display='block';const fr=fig.getBoundingClientRect();
    let left=e.clientX-fr.left+14;if(left+tip.offsetWidth>fr.width-8)left=e.clientX-fr.left-tip.offsetWidth-14;
    tip.style.left=left+'px';tip.style.top=(e.clientY-fr.top-10)+'px'});
  hit.addEventListener('mouseleave',()=>{tip.style.display='none';cross.setAttribute('visibility','hidden')});
});
"""


def page(refresh: int = 30) -> str:
    dec = training_runs()
    gap = training_runs(LOGS_GAP, RUNS_GAP, GAP_LEARNERS)
    ev = training_runs(LOGS_DEC, RUNS_DEC, DEC_LEARNERS)
    runs = ev + gap + dec
    bench, prog = benchmark()
    items = checklist(dec, bench, prog, gap, ev)
    done = sum(r["status"] == "done" for r in runs)
    steps = sum(r["steps"] for r in runs)
    total = sum(r["steps_total"] for r in runs) or 1
    eta = max([r["eta_s"] for r in runs] + [0])
    remaining = sum(i["state"] in ("todo", "running", "failed") for i in items)
    tests = next(i for i in items if i["name"] == "Automated tests")
    opt = next((b for b in bench if b["method"] == "oracle_peak"), None)
    tiles = [
        (
            f"{done} / {len(runs)}",
            "training runs finished",
            f"{100 * steps / total:.0f} % of all steps",
        ),
        (
            fmt_eta(eta) if eta > 0 else ("done" if runs and done == len(runs) else "–"),
            "until the last run ends",
            "from current speed",
        ),
        (
            f"{opt['peak']:.1f} %" if opt else "–",
            "best possible peak cut",
            "validation days, perfect foresight",
        ),
        (str(remaining), "checklist items still open", f"of {len(items)}"),
        (
            tests["detail"].split(",")[0] if tests["state"] != "todo" else "–",
            "automated tests",
            tests["detail"].split("(")[-1].rstrip(")")
            if tests["state"] != "todo"
            else "not recorded",
        ),
    ]
    h = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        f'<meta http-equiv="refresh" content="{refresh}">' if refresh else "",
        f"<title>GovGridMARL revision status</title><style>{CSS}</style></head><body><main>",
        "<h1>Revision status: feeder, real days, new baselines</h1>",
        f'<p class="sub">Read from disk at {time.strftime("%H:%M:%S on %d %b %Y")}.'
        + (f" The page reloads every {refresh} seconds." if refresh else " Static snapshot.")
        + f' <a href="{"/grid" if refresh else "grid_replay.html"}">Grid replay: watch every '
        "controller on real days</a></p>",
        '<div class="tiles">'
        + "".join(
            f'<div class="tile"><b>{a}</b><span>{b}</span><small>{c}</small></div>'
            for a, b, c in tiles
        )
        + "</div>",
    ]

    def runs_section(title: str, rs: list[dict], learners: dict, foot: str) -> None:
        h.append(
            f"<h2>{title}</h2><div class='card'><table><tr><th>Learner</th><th class='n'>Seed</th><th>Progress</th>"
            "<th class='n'>Steps</th><th class='n'>Steps/s</th><th class='n'>Time left</th><th class='n'>Peak cut, training</th>"
            "<th class='n'>Peak cut, last check</th><th>Status</th></tr>"
        )
        for r in rs:
            p = 100 * r["update"] / r["updates"] if r["updates"] else 0
            last = f"{r['eval'][-1][1]:.1f} %" if r["eval"] else "–"
            h.append(
                f"<tr><td>{r['label']}</td><td class='n'>{r['seed']}</td>"
                f"<td><span class='prog'><i style='width:{p:.1f}%'></i></span>{r['update']} / {r['updates']} updates</td>"
                f"<td class='n'>{r['steps']:,}</td><td class='n'>{r['sps']:.0f}</td><td class='n'>{fmt_eta(r['eta_s'])}</td>"
                f"<td class='n'>{r['train_peak']:.1f} %</td><td class='n'>{last}</td><td>{chip(r['status'])}</td></tr>"
            )
        if not rs:
            h.append("<tr><td colspan='9' class='empty'>No training logs yet.</td></tr>")
        h.append("</table></div><div class='grid3' style='margin-top:12px'>")
        ymax = nice_max(
            max([y for r in rs for _, y, _ in r["eval"] if y == y] + [1.0])
        )  # one scale
        for key, (label, _) in learners.items():
            h.append(line_chart(label, [r for r in rs if r["key"] == key], key, ymax))
        h.append(f"</div><p class='foot' style='margin-top:8px'>{foot}</p>")

    if ev:
        runs_section(
            "Evidence batch, 10 December: corrected reward",
            ev,
            DEC_LEARNERS,
            "All use the daily-peak reward and the comfort shield on the 33-bus feeder with real London days. "
            "Privacy runs have 600,000 steps, the others 200,000.",
        )
        shown = False
        for tag, title, sub in DEC_SETS:
            base = "baselines" if tag == "dec" else tag.replace("dec_", "base_")
            rows, _ = benchmark(names=(base, tag), labels=DEC_METHODS)
            if not any(r["seeds"] > 1 for r in rows):
                continue
            if not shown:
                h.append(
                    "<h2>Evidence batch: results on homes never seen in training</h2><div class='grid2'>"
                )
                shown = True
            h.append(
                bar_chart(
                    f"Peak reduction: {title}",
                    f"{sub}; % of the uncontrolled peak",
                    [
                        (b["label"], b["peak"], f"{b['days']} days, {b['seeds']} seed(s)")
                        for b in rows
                    ],
                    " %",
                )
            )
        if shown:
            h.append("</div>")
    if gap:
        runs_section(
            "Experiments: why does the fixed timetable win?",
            gap,
            GAP_LEARNERS,
            "All are MAPPO with the comfort shield. Experiment 1 continues the December runs, so its step count "
            "starts again at zero. Curves show the in-training check on training homes; the validation numbers "
            "appear in the validation section once the runs are evaluated.",
        )
    runs_section(
        "Training runs of 9 December",
        dec,
        LEARNERS,
        "The in-training check uses training homes. The numbers that count are in the validation table below "
        "(homes and days the policy has never seen).",
    )

    h.append("<h2>Validation: unseen London homes, unseen days</h2><div class='grid2'>")
    h.append(
        bar_chart(
            "Peak reduction",
            "Mean over validation days, % of the uncontrolled peak",
            [(b["label"], b["peak"], f"{b['days']} days, {b['seeds']} seed(s)") for b in bench],
            " %",
        )
    )
    h.append(
        bar_chart(
            "Half-hours below the voltage limit",
            "Mean per day; fewer is better",
            [(b["label"], b["uv"], f"{b['clean_days']:.0f} % of days without any") for b in bench],
            "",
        )
    )
    h.append("</div>")
    if bench:
        h.append(
            "<details open><summary>Table view</summary><div class='card'><table><tr><th>Method</th><th class='n'>Peak cut %</th>"
            "<th class='n'>Under-voltage half-hours / day</th><th class='n'>Days without under-voltage %</th>"
            "<th class='n'>Comfort violations / day</th><th class='n'>Jain (relative)</th><th class='n'>Days</th><th class='n'>Seeds</th></tr>"
        )
        for b in bench:
            h.append(
                f"<tr><td>{b['label']}</td><td class='n'>{b['peak']:.2f}</td><td class='n'>{b['uv']:.2f}</td>"
                f"<td class='n'>{b['clean_days']:.0f}</td><td class='n'>{b['comfort']:.2f}</td><td class='n'>{b['jain']:.3f}</td>"
                f"<td class='n'>{b['days']}</td><td class='n'>{b['seeds']}</td></tr>"
            )
        h.append("</table></div></details>")
    else:
        h.append(
            f"<p class='empty'>Benchmark still computing: {prog['days_done']} of 36 validation days done.</p>"
        )

    aus, _ = benchmark(names=("ausgrid",))
    if aus:
        h.append(
            "<h2>Transfer: Australian homes, policies trained on London homes</h2><div class='grid2'>"
        )
        h.append(
            bar_chart(
                "Peak reduction",
                "Mean over Ausgrid validation days, % of the uncontrolled peak",
                [(b["label"], b["peak"], f"{b['days']} days, {b['seeds']} seed(s)") for b in aus],
                " %",
            )
        )
        h.append(
            bar_chart(
                "Half-hours below the voltage limit",
                "Mean per day; fewer is better",
                [
                    (b["label"], b["uv"], f"{b['clean_days']:.0f} % of days without any")
                    for b in aus
                ],
                "",
            )
        )
        h.append(
            "</div><p class='foot' style='margin-top:8px'>The timetable was built on Australian training days. The learners never saw "
            "Australian data. The validation pool is 62 households, repeated to fill the feeder.</p>"
        )

    h.append("<h2>Work and tests remaining</h2><div class='card'><table class='list'>")
    for i in items:
        h.append(
            f"<tr><td>{chip(i['state'])}</td><td><b>{html.escape(i['name'])}</b></td><td>{html.escape(i['detail'])}</td></tr>"
        )
    h.append("</table></div>")

    h.append(
        "<h2>Data on disk</h2><div class='card'><table><tr><th>Dataset</th><th>File in data/processed</th><th class='n'>Size</th></tr>"
    )
    for n, f, s in data_status():
        h.append(f"<tr><td>{n}</td><td>{f}</td><td class='n'>{s}</td></tr>")
    h.append(
        "</table></div><p class='foot'>Source: results/logs_feeder, results/runs_feeder, results/tables, data/processed. "
        "Built by scripts/revision_dashboard.py.</p>"
    )
    h.append(f"</main><script>{JS}</script></body></html>")
    return "".join(h)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        try:
            if self.path.split("?")[0].rstrip("/") == "/grid":
                import grid_replay_page  # same folder; recorded days of experiments/grid_replay.py

                body = grid_replay_page.page(served=True).encode("utf-8")
            else:
                body = page().encode("utf-8")
            self.send_response(200)
        except Exception as exc:  # show the error instead of a blank page
            body = f"<pre>dashboard error: {html.escape(repr(exc))}</pre>".encode()
            self.send_response(500)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--once", action="store_true", help="write results/revision_dashboard.html and exit"
    )
    ap.add_argument(
        "--tests", action="store_true", help="run the test suite first and record the result"
    )
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    if args.tests:
        run_tests()
    if args.once:
        out = REPO / "results" / "revision_dashboard.html"
        out.write_text(page(refresh=0), encoding="utf-8")
        print(f"wrote {out}")
        return 0
    print(f"dashboard on http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
