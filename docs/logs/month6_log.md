# Month-6 Log — Consolidation & scale test (status at 3 Dec 2026)

**Period:** November 2026 (first half) · **Phase:** P2 Fairness & Safety · **Author:** Vidura

## Deliverables

| # | Task | Status | Evidence |
|---|------|--------|----------|
| m6-t1 | IEEE-118 scale-up | Done | `GridMARLEnv(case="ieee118")`, `configs/env/ieee118.yaml`, three 100k-step runs, action masking |
| m6-t2 | IEEE-118 feasibility | Done | `docs/reports/phase2_milestone_report.md` §4: scale demonstration only |
| m6-t3 | Larger / contingency cases | Done | heat wave, signal loss, N-1, unseen households: `results/tables/month6_summary.csv` |
| m6-t4 | Robustness across profiles & seeds | Done | five seeds × 500k, five synthetic populations, 5,402 real London households |
| m6-t5 | Threshold sensitivity | Done | comfort × 0.8–1.2, rating × 1.3–1.6 |
| m6-t6 | Consolidate Phase-2 results | Done | `experiments/consolidate_month6.py`, `results/figures/month6_*.png` |
| m6-t7 | Reproducibility scripts | Done | `scripts/reproduce.sh`, `make reproduce` |
| m6-t8 | Phase-2 milestone report | Done | `docs/reports/phase2_milestone_report.md` |
| m6-t9 | Code review & refactor | Done (3 Dec) | `docs/reports/code_review_m6.md`, shared `evaluation/stats.py`, NumPy power-flow backend, vectorised observations |
| m6-t10 | Literature refresh | Done | `docs/lit_notes/lit_refresh_2026-11.md` |
| m6-t11 | Workshop paper draft | Done (3 Dec) | `docs/papers/workshop_paper_draft.md`: learned constraints versus action masking |
| m6-t12 | Submission prep (optional) | Partly | Word build of the draft exists; no venue chosen, needs the supervisor |
| m6-t13 | Update Methods + Results chapters | Done (3 Dec) | Chapter 3 section 3.7, Chapter 4 section 4.7, Chapter 5 section 5.7 |
| m6-t14 | Back up & tag release | Done (3 Dec) | tag `v0.6.0`, `backups/govgridmarl_v0.6.0.bundle` |
| m6-t15 | Phase-2 gate review | Packet ready, sign-off open | `docs/reports/phase2_gate_review.md`; the decision is the supervisor's |

Also closed: **m3-t9** five-seed Phase-1 baselines (`results/tables/phase1_five_seed.csv`).

## Decisions

1. **Governed controller for Phase 3:** joint Lagrangian + comfort mask. The Lagrangian handles network-level constraints and fairness; the mask enforces the per-household limit at run time, because the learned constraint does not transfer to unseen households (0.203 violating hours) or to tighter limits (0.216).
2. **IEEE-118** is a scale demonstration, not a gate dependency.
3. **Real data in the pipeline:** Low Carbon London is available as `env.data.source=lcl`. Which population is primary in the thesis is a question for the supervisor.
4. **Power-flow backend:** built-in NumPy Newton–Raphson is the fallback when LightSim2Grid cannot load. Windows Application Control blocked LightSim2Grid during the afternoon of 14 Nov and allowed it again in the evening; results are identical on both.
5. **EU AI Act date:** high-risk obligations apply from 2 December 2027 (Regulation (EU) 2026/1744). Proposal, review paper and Chapters 1–2 to be updated.

## Known issues / open items

* Real London households reach an 11.5 % peak cut; the 15 % target is not met there.
* IEEE-118 evidence is one seed at 100k steps. LightSim2Grid does not reproduce pandapower on case118, so the NumPy solver is mandatory there (a first evaluation with LightSim2Grid wrongly showed 30 % thermal violations).
* The convergence rule does not suit constrained runs (multiplier drift).
* "Fairness-First AI in Demand Response" (IITCEE 2026, Jain 0.65 → 0.92) must be read in full before the novelty claim.
* Supervisor meeting outcomes #3 and #4 are still blank; no notes exist for 14 Oct, 28 Oct or 11 Nov.
