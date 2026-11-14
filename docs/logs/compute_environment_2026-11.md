# Compute and installation record — 14 Nov 2026 (m1-t3 follow-up, m6-t7)

Laptop: 24 logical cores, NVIDIA GeForce RTX 5060 Laptop GPU (8 GB), Windows 11, project venv `.venv` (Python 3.11.9), drive V: 98 GB with 15 GB free after today's downloads.

## What changed since the 20 Oct checkpoint

| item | finding | action |
|---|---|---|
| **LightSim2Grid blocked** | `ImportError: DLL load failed while importing lightsim2grid_cpp: An Application Control policy has blocked this file.` Windows Application Control (Smart App Control / WDAC) now refuses the unsigned native module; it loaded on 20 Oct. The environment silently fell back to pandapower's Python solver: 72 ms per power flow instead of 0.1 ms, training at 66 instead of 1,400 env-steps/s. | **Built-in NumPy Newton–Raphson backend** (`Ieee14PowerFlow(backend="numpy")`, automatic fallback). It uses the admittance matrices pandapower itself builds, so it solves the same equations: voltages agree with pandapower to 1e-7 pu, loadings to 1e-6, with renewables and N-1 outages (`tests/test_env.py::test_numpy_backend_matches_pandapower`). 0.2 ms per solve on IEEE-14, 2.7 ms on IEEE-118. A training run with the new backend reproduces the LightSim learning curve to the printed precision. No Windows security setting was changed. |
| **black blocked** | same policy blocks black's compiled parser | formatting moved to `ruff format` (same 100-column style) |
| **Throughput** | 884 env-steps/s single process with the NumPy backend (power plan "Silent" active); ≈ 240 per process with 10–15 in parallel | Month-6 plan sized accordingly: five-seed confirmation at 500k steps, everything else at 250k |
| **pandoc** | not installed | installed per-user with winget (`JohnMacFarlane.Pandoc`); `make thesis` now also writes `thesis.docx` |
| **Python packages added** | `openpyxl` (LCL tariff sheet), `inflate64` (Deflate64 archives), `markdown` | in the venv; `requirements-show.txt` updated |
| **Real data** | `data/raw/` was empty | Low Carbon London (796 MB zip + household ACORN table + tariff sheet) and UCI household power (20 MB) downloaded; `scripts/build_lcl_dataset.py` → `data/processed/lcl_profiles.npz` |

## GPU decision (m1-t3)

The venv keeps CPU PyTorch (2.12.0+cpu). The policies are two-layer 128-unit MLPs on 17-dimensional observations and the bottleneck is the environment (power flow + Python stepping), which is CPU-bound; ten CPU processes in parallel outperform one GPU process by an order of magnitude for this workload. Installing the CUDA build (≈ 3 GB, cu128 for the RTX 50 series) is deferred to Phase 3, where SHAP over large batches and DP-SGD per-sample gradients benefit from it; it was not installed today because 15 training processes held the torch DLLs open and a mid-batch reinstall would have invalidated the running experiments.

## Things only the owner of the machine can decide

* Whether to allow `lightsim2grid` in Smart App Control (it would restore the last factor ≈ 1.6 in speed; not required any more).
* The power plan: the laptop is on the vendor "Silent" profile; "Balanced"/"Performance" would shorten the long batches.

## Reproduction

`PYTHON=.venv/Scripts/python bash scripts/reproduce.sh [checks|data|phase1|phase2|month6|report]` — see the header of the script for the stages and their run times.

## Update, 14 Nov evening

LightSim2Grid loaded again from about 22:00 without any change on our side (the Application Control verdict appears to be reputation-based and transient). `pf_backend: auto` therefore uses LightSim2Grid when it loads and the NumPy solver otherwise; runs from both backends give the same results on IEEE-14. On IEEE-118 LightSim2Grid does not reproduce pandapower, so that case is pinned to the NumPy solver. Background training processes were also being throttled by Windows efficiency mode on the hybrid CPU (about 30 steps/s per process); setting their priority to AboveNormal restored 100-350 steps/s. `scripts/reproduce.sh` users on Windows should do the same for long batches.
