# Phase-2 gate review packet (task m6-t15)

**Prepared:** 3 Dec 2026 · **Decision owner:** supervisor (Dr. Akila Wijethunga), co-supervisor (Dr. Anuradha Ariyaratne) · **Status:** candidate recommendation recorded; **supervisor decision not yet recorded** (no meeting notes exist for the bi-weekly meetings of 14 Oct, 28 Oct, 11 Nov or 25 Nov).

## Gate criteria and evidence

| criterion | evidence | status |
|---|---|---|
| Zero safety violations | joint Lagrangian, 5 seeds × 500k: 0.000 violating hours on 20 protocol days; mask learner 0.000 | met |
| Jain ≥ 0.85 | 0.969 on relative burden (basis amended 20 Oct with a feasibility study); 0.64 on kWh burden | met on the amended basis |
| Peak cut ≥ 15 % | 15.24 ± 0.07 % on the reference population; 4 of 5 synthetic populations; 11.5 % on real London households | met on the reference population |
| Evidence quality | pre-registered protocol, five seeds, stress / N-1 / signal-loss / transfer / sensitivity tests, one-command reproduction, 62 tests | met |

Sources: `docs/reports/phase2_milestone_report.md`, `results/tables/month6_targets.csv`, `test.html`.

## Candidate's recommendation

**Go to Phase 3**, on IEEE-14, with the *joint Lagrangian + comfort mask* controller as the governed baseline, and with three items carried forward as declared thesis findings rather than open defects:

1. the kWh-fairness infeasibility and the amended basis;
2. the peak-reduction shortfall on real London households;
3. the non-transfer of learned constraints, answered by the mask.

Phase 3 was started on this recommendation (federated learning and privacy, December) so that the calendar holds; nothing in Phase 3 depends on a choice the supervisors still have to make, except which population is primary in the final evaluation.

## Decisions requested from the supervisors

| # | question | default taken until decided |
|---|---|---|
| 1 | Is relative burden accepted as the thesis fairness metric? | yes, with kWh reported alongside |
| 2 | Primary population: synthetic (reference) or real London households? | both reported; synthetic is the gate reference |
| 3 | Peak target read against no control or against rule-based control? | against no control |
| 4 | IEEE-118: scale demonstration or future work? | scale demonstration, one table |
| 5 | Workshop paper (`docs/papers/workshop_paper_draft.md`): submit, and where? | draft ready, not submitted |

## Sign-off

| role | name | decision | date |
|---|---|---|---|
| Supervisor | Dr. Akila Wijethunga | | |
| Co-supervisor | Dr. Anuradha Ariyaratne | | |
