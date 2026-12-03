# Research Roadmap (Jun 2026 -> May 2027)

The thesis runs over 12 months in 5 phases, 180 tasks total (15/month),
grounded in the proposal Gantt. Source of truth: `GovGridMARL_Research_Path.html`.

## Phases & milestones

| Phase | Window | Focus | Milestone gate |
|---|---|---|---|
| **P1 - Foundation & Baseline** | Jun-Aug 2026 | Setup, literature, baseline MARL | Review >=50 papers; baseline MARL converges on IEEE-14 |
| **P2 - Fairness & Safety** | Sep-Nov 2026 | Multi-objective + constrained RL | Jain >=0.85; >=15% peak cut; zero safety violations |
| **P3 - Privacy, XAI & Audit** | Dec 2026-Feb 2027 | FL+DP, SHAP, governance layer | DP epsilon <=1.0; SHAP fidelity >=90%; audit log 100% coverage |
| **P4 - Integration & Compliance** | Mar-Apr 2027 | End-to-end pipeline + EU AI Act | E2E pipeline passes; Annex IV checklist met |
| **P5 - Submission** | May 2027 | Finalise, submit, publish | Thesis submitted; repo public with CI passing |

## Months

| # | Month | Theme |
|---|---|---|
| 1 | Jun 2026 | Project setup & literature kickoff |
| 2 | Jul 2026 | Literature synthesis & environment modelling |
| 3 | Aug 2026 | Baseline MARL convergence on IEEE-14 |
| 4 | Sep 2026 | Multi-objective & fairness formulation |
| 5 | Oct 2026 | Safe RL & constraint satisfaction |
| 6 | Nov 2026 | Consolidation & scale test (IEEE-118) |
| 7 | Dec 2026 | Federated learning & privacy |
| 8 | Jan 2027 | Explainability (XAI / SHAP) |
| 9 | Feb 2027 | Audit logging & governance layer |
| 10 | Mar 2027 | Integration & end-to-end pipeline |
| 11 | Apr 2027 | Evaluation, DSR validation & write-up |
| 12 | May 2027 | Finalise, submit & publish |

## Status (updated 2026-12-03)

| Month | Status | Evidence |
|---|---|---|
| 1 | complete (15/15; m1-t12 closed in Month 4 by the Markdown thesis pipeline) | `docs/logs/month1_log.md`, CHANGELOG 0.1.x / 0.4.0 |
| 2 | complete except m2-t15 (meeting to schedule) | CHANGELOG 0.2.0, `results/logs/validate_env_*.log` |
| 3 | complete (m3-t9 five-seed run closed 14 Nov); m3-t15 sign-off pending | CHANGELOG 0.3.0, `docs/reports/phase1_milestone_report.md` — **Phase-1 gate PASS** |
| 3+ | supervisor additions done: power-flow/NR analysis + bus-selection evidence in dashboard, energy-share (generation mix) scenario + sweep | `scripts/grid_analysis.py`, `docs/design/grid_electrical_basis.md`, `results/tables/energy_share_summary.csv` |
| 4 | complete (15/15) - Jain gate amended to relative burden with feasibility evidence; Jain target met, peak target on 2/3 populations | CHANGELOG 0.4.0, `docs/logs/month4_log.md`, `docs/reports/fairness_tradeoff.md` |
| 5 | complete (15/15) - **zero safety violations at no peak cost** (Lagrangian / PID, joint agent), N-1 + stress tests; peak target open on population 0 | CHANGELOG 0.5.0, `docs/logs/month5_log.md`, `docs/reports/safety_results.md` |
| 6 | complete except t12 (optional submission prep) and t15 (gate sign-off, needs the supervisor): five-seed gate result, IEEE-118, real London data, robustness, chapters, workshop draft, tag v0.6.0 | CHANGELOG 0.6.0, `docs/logs/month6_log.md`, `docs/reports/phase2_gate_review.md` |
| 7 | complete except t15 (meeting 5): FedAvg 15.0 % vs centralised 16.0 %; DP at eps 1 per household-day 13.4 % from scratch, 15.07 % with public pre-training; public model alone 15.25 %; attacks at chance at eps 1 | CHANGELOG 0.7.0, `docs/logs/month7_log.md`, `docs/thesis/06_privacy.md` |
| 8 | t1-t5 done ahead of schedule (plan to 9 Jan 2027): exact Shapley explainer, fidelity 94.3 % at 5 of 15 groups (87.1 % on non-default decisions), KernelSHAP and LIME comparison; t6-t15 open | CHANGELOG 0.8.0-dev, `docs/logs/month8_log.md`, `docs/reports/explainability_results.md` |

Kick-start demo: double-click `Start_Show.bat` (Windows) or run `python scripts/showcase.py`.

## Month 1 (Jun 2026)

1. **Initialise version-controlled repo**  <- this deliverable
2. Build reproducible Python environment (`environment.yml` / lockfile)
3. Provision & test compute (GPU smoke job)
4. Set up experiment tracking (W&B / MLflow + Hydra)
5. Refine research questions & scope (1-page note)
6. Assemble reference library (105-entry BibTeX -> Zotero)
7. Deep-read core MARL-for-DR papers (x15)
8. Deep-read safe / constrained RL
9. Deep-read fairness & energy-justice
10. Draft lit-review: MARL-for-DR cluster
11. Build framework comparison matrix
12. Set up thesis LaTeX template
13. Smoke-test Grid2Op (L2RPN sandbox)
14. Solve IEEE-14 power flow (pandapower Newton-Raphson)
15. Month-1 log & supervisor meeting #1
