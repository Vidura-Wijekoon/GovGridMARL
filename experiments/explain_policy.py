"""Month-8 explainability study: SHAP attributions, sanity checks, fidelity, LIME (m8-t1 .. t5).

For every policy in ``--runs`` the script replays the 20 protocol days, samples decisions
(household x hour), and computes exact grouped Shapley values of the actor
(:class:`govgridmarl.explainability.ShapExplainer`).

Sanity checks (m8-t3)
  efficiency         attributions sum to f(x) - E f  (max absolute gap)
  shield             actions forbidden by the comfort mask receive zero attribution
  library            agreement with ``shap.KernelExplainer`` on the raw inputs
  randomisation      attributions of a re-initialised network must not resemble the trained ones
  direction          rank correlation between a feature's value and its attribution

Fidelity (m8-t4), measured on the policy itself, not on a surrogate
  agree@k            share of decisions where the policy restricted to the k top-ranked groups
                     takes the same action as the full policy (target: >= 90 %)
  err@k              absolute error of the expected curtailment level
  deletion@k         change of the expected curtailment when those k groups are removed
  each against a random ranking of the same size.

Method comparison (m8-t5), household identity held fixed for all methods
  exact Shapley, KernelSHAP (300 model samples), LIME (1 000 samples), random ranking:
  fidelity of the ranking, rank agreement with the exact values, run-to-run stability, time.

Outputs: ``results/tables/month8_{importance,fidelity,sanity,methods}.csv``,
``results/tables/month8_examples.json``, figures ``month8_importance.png``,
``month8_fidelity.png``, ``month8_local_example.png``.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "src", REPO_ROOT / "envs", REPO_ROOT / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
warnings.filterwarnings("ignore")

from omegaconf import OmegaConf  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from consolidate_month6 import env_for  # noqa: E402
from govgridmarl.explainability import (  # noqa: E402
    ShapExplainer,
    describe,
    fidelity_curve,
    shapley_matrix,
)

DEFAULT_RUNS = (
    "results/runs_m6/mappo_lagrangian/seed0_jointmask_p42",
    "results/runs_m7/ippo_fed/seed0_fed_dp_e1",
)
NICE = {
    "seed0_jointmask_p42": "Governed controller (joint Lagrangian + mask)",
    "seed0_fed_dp_e1": "Federated + DP (eps = 1)",
}


def collect(env, agent, days, use_mask):
    """All decisions of the deterministic policy on the given days."""
    agents = env.possible_agents
    out = {k: [] for k in ("obs", "ids", "mask", "act", "hour", "day")}
    for d in days:
        obs, _ = env.reset(seed=d, options={"day_scale": 1.0})
        t = 0
        while env.agents:
            o = np.stack([obs[a] for a in agents])
            mask = env.action_mask() if use_mask else np.ones((len(agents), env.n_levels), bool)
            a, _, _ = agent.act(o, env.state(), deterministic=True, mask=mask if use_mask else None)
            out["obs"].append(o)
            out["ids"].append(np.arange(len(agents)))
            out["mask"].append(mask)
            out["act"].append(a)
            out["hour"].append(np.full(len(agents), t))
            out["day"].append(np.full(len(agents), d))
            obs, *_ = env.step({ag: int(a[i]) for i, ag in enumerate(agents)})
            t += 1
    return {k: np.concatenate(v) for k, v in out.items()}


def sub_shapley(table: np.ndarray, G: int) -> np.ndarray:
    """Shapley values of the first G-1 groups with the last group (identity) always present."""
    return shapley_matrix(G - 1) @ table[2 ** (G - 1) :]


def group_sum(ex: ShapExplainer, raw: np.ndarray) -> np.ndarray:
    return np.array([raw[list(ix)].sum() for _, ix in ex.groups])


def jaccard(a, b) -> float:
    a, b = set(map(int, a)), set(map(int, b))
    return len(a & b) / max(1, len(a | b))


def study(run_dir: Path, args, rng) -> dict:
    from govgridmarl.agents.ppo_core import PPOFamilyAgent

    np.random.seed(0)  # KernelSHAP and LIME draw from the global generator
    cfg = OmegaConf.load(run_dir / "config.yaml")
    agent = PPOFamilyAgent.from_checkpoint(run_dir / "checkpoints" / "final.pt")
    use_mask = bool(agent.cfg.extra.get("action_mask", False))
    env = env_for(cfg)
    data = collect(env, agent, [10_000 + k for k in range(20)], use_mask)
    bgd = collect(env, agent, [20_000 + k for k in range(5)], use_mask)
    pick = rng.choice(len(bgd["obs"]), args.n_bg, replace=False)
    ex = ShapExplainer(agent, bgd["obs"][pick], bgd["ids"][pick])
    G, A = ex.G, agent.n_actions
    lv = np.arange(A) / (A - 1)
    name = NICE.get(run_dir.name, run_dir.name)
    step_pct = 100.0 * float(getattr(env, "max_curtail", 0.5)) / (A - 1)

    rand_agent = copy.deepcopy(agent)
    torch.manual_seed(7)
    for m in rand_agent.nets.modules():
        if isinstance(m, torch.nn.Linear):
            m.reset_parameters()
    ex_rand = ShapExplainer(rand_agent, bgd["obs"][pick], bgd["ids"][pick])

    idx = rng.choice(len(data["obs"]), args.n_explain, replace=False)
    phi_c, vals, hours, acts, outs = [], [], [], [], []
    curves = {"shap": [], "random": []}
    eff, shield, rand_rho = [], [], []
    examples, tables_cmp = [], []
    t0 = time.time()
    for n, j in enumerate(idx):
        mask = data["mask"][j] if use_mask else None
        e = ex.explain(data["obs"][j], int(data["ids"][j]), mask, keep_table=True)
        assert e.action == int(data["act"][j]), "explained action differs from the rollout"
        phi_c.append(e.attribution("curtailment"))
        vals.append(e.values)
        hours.append(int(data["hour"][j]))
        acts.append(e.action)
        outs.append(e.output())
        eff.append(e.efficiency_gap())
        if mask is not None and not mask.all():
            shield.append(float(np.abs(e.phi[:, ~mask]).max()))
        curves["shap"].append(fidelity_curve(e.table, e.ranking("action")))
        rc = [fidelity_curve(e.table, rng.permutation(G)) for _ in range(5)]
        curves["random"].append({k: np.mean([c[k] for c in rc], axis=0) for k in rc[0]})
        if n < args.n_random:
            er = ex_rand.explain(data["obs"][j], int(data["ids"][j]), mask)
            rand_rho.append(spearmanr(e.attribution(), er.attribution()).statistic)
        if n < args.n_compare:
            tables_cmp.append((int(j), e.table.copy()))
        if len(examples) < 6 and e.action > 0 and n % 7 == 0:
            examples.append(
                {
                    "policy": name,
                    "day": int(data["day"][j]),
                    "hour": int(data["hour"][j]),
                    "household": int(data["ids"][j]),
                    "action": e.action,
                    "text": describe(e, step_pct),
                    "attribution_pts": {
                        nm: round(100 * float(a), 2) for nm, a in zip(e.names, e.attribution())
                    },
                }
            )
        if (n + 1) % 50 == 0:
            print(
                f"  {name}: {n + 1}/{len(idx)} decisions, {(time.time() - t0) / (n + 1):.2f} s each",
                flush=True,
            )
    t_exact = (time.time() - t0) / len(idx)
    phi_c, vals, acts = np.array(phi_c), np.array(vals), np.array(acts)
    base_action = int(np.argmax(ex.probs(ex.bg_obs, ex.bg_ids).mean(0)))

    imp = pd.DataFrame(
        {
            "policy": name,
            "feature": ex.names,
            "mean_abs_pts": 100 * np.abs(phi_c).mean(0),
            "mean_signed_pts": 100 * phi_c.mean(0),
            "value_attr_spearman": [
                spearmanr(vals[:, g], phi_c[:, g]).statistic if np.ptp(vals[:, g]) > 0 else np.nan
                for g in range(G)
            ],
        }
    ).sort_values("mean_abs_pts", ascending=False)

    nd = acts != base_action  # decisions that differ from the default action
    fid = []
    for method, cs in curves.items():
        for k in range(G + 1):
            fid.append(
                {
                    "policy": name,
                    "ranking": method,
                    "k": k,
                    "agree": float(np.mean([c["agree"][k] for c in cs])),
                    "agree_non_default": float(
                        np.mean([c["agree"][k] for c, f in zip(cs, nd) if f])
                    )
                    if nd.any()
                    else np.nan,
                    "err": float(np.mean([c["err"][k] for c in cs])),
                    "del_change": float(np.mean([c["del_change"][k] for c in cs])),
                }
            )
    fid = pd.DataFrame(fid)
    fs = fid[fid.ranking == "shap"].set_index("k")
    k90 = int(fs.index[(fs.agree >= 0.9).to_numpy()].min())
    k90nd = int(fs.index[(fs.agree_non_default >= 0.9).to_numpy()].min()) if nd.any() else -1

    # ---- method comparison on the first n_compare decisions (identity = context)
    import shap
    from lime.lime_tabular import LimeTabularExplainer

    lime_ex = LimeTabularExplainer(
        data["obs"], mode="regression", discretize_continuous=False, random_state=0
    )
    scale, mean = lime_ex.scaler.scale_, lime_ex.scaler.mean_
    recs, lib_r = [], []
    always = (G - 1,)
    for j, table in tables_cmp:
        x, i = data["obs"][j], int(data["ids"][j])
        mask = data["mask"][j] if use_mask else None
        f = lambda z, i=i, mask=mask: ex.probs(z, i, mask).astype(np.float64) @ lv
        exact = sub_shapley(table, G) @ lv
        ranks, times = {"exact": np.argsort(-np.abs(exact))}, {"exact": t_exact / 2}
        attr = {"exact": exact}
        stab = {"exact": 1.0}
        t = time.time()
        ks = shap.KernelExplainer(f, ex.bg_obs, silent=True)
        kv = [
            group_sum(ex, np.asarray(ks.shap_values(x, nsamples=300, silent=True)))
            for _ in range(2)
        ]
        times["kernel_shap"] = (time.time() - t) / 2
        attr["kernel_shap"], ranks["kernel_shap"] = kv[0], np.argsort(-np.abs(kv[0]))
        stab["kernel_shap"] = jaccard(
            np.argsort(-np.abs(kv[0]))[:3], np.argsort(-np.abs(kv[1]))[:3]
        )
        t = time.time()
        lvs = []
        for rep in range(2):
            lime_ex.random_state = np.random.RandomState(rep)
            le = lime_ex.explain_instance(x, f, num_features=len(x), num_samples=1000)
            w = np.zeros(len(x))
            for fi, wt in le.as_map()[next(iter(le.as_map()))]:
                w[fi] = wt
            lvs.append(group_sum(ex, w * (x - mean) / scale))
        times["lime"] = (time.time() - t) / 2
        attr["lime"], ranks["lime"] = lvs[0], np.argsort(-np.abs(lvs[0]))
        stab["lime"] = jaccard(np.argsort(-np.abs(lvs[0]))[:3], np.argsort(-np.abs(lvs[1]))[:3])
        ranks["random"], attr["random"], stab["random"], times["random"] = (
            rng.permutation(G - 1),
            None,
            np.nan,
            0.0,
        )
        if len(lib_r) < 5:  # library cross-check with a large sampling budget
            big = group_sum(ex, np.asarray(ks.shap_values(x, nsamples=4000, silent=True)))
            lib_r.append(float(np.corrcoef(big, exact)[0, 1]))
        for mth, rk in ranks.items():
            c = fidelity_curve(table, rk, always=always)
            recs.append(
                {
                    "policy": name,
                    "method": mth,
                    "agree@3": c["agree"][3],
                    "agree@5": c["agree"][5],
                    "err@3": c["err"][3],
                    "deletion@3": c["del_change"][3],
                    "spearman_vs_exact": spearmanr(np.abs(attr[mth]), np.abs(exact)).statistic
                    if attr[mth] is not None
                    else np.nan,
                    "top3_overlap_exact": jaccard(rk[:3], ranks["exact"][:3]),
                    "top3_stability": stab[mth],
                    "seconds": times[mth],
                }
            )
    methods = pd.DataFrame(recs).groupby(["policy", "method"], sort=False).mean().reset_index()
    methods["n_decisions"] = len(tables_cmp)

    sanity = pd.DataFrame(
        [
            {
                "check": "efficiency: max |sum(phi) - (f(x) - E f)|",
                "value": float(np.max(eff)),
                "pass": bool(np.max(eff) < 1e-4),
            },
            {
                "check": "shield: max |phi| on forbidden actions",
                "value": float(np.max(shield)) if shield else 0.0,
                "pass": (np.max(shield) < 1e-5) if shield else True,
            },
            {
                "check": "library: Pearson r, KernelSHAP (4000 samples) vs exact",
                "value": float(np.mean(lib_r)),
                "pass": bool(np.mean(lib_r) > 0.95),
            },
            {
                "check": "randomisation: Spearman rho of signed attributions, trained vs re-initialised network",
                "value": float(np.nanmean(rand_rho)),
                "pass": bool(np.nanmean(rand_rho) < 0.5),
            },
            {
                "check": "fidelity: smallest k with action agreement >= 90 %",
                "value": k90,
                "pass": bool(k90 <= 5),
            },
            {
                "check": "fidelity: same, decisions that differ from the default action",
                "value": k90nd,
                "pass": bool(0 <= k90nd <= 5),
            },
            {
                "check": "share of decisions that differ from the default action",
                "value": float(nd.mean()),
                "pass": True,
            },
            {"check": "seconds per exact explanation", "value": t_exact, "pass": True},
        ]
    )
    sanity.insert(0, "policy", name)
    return {
        "name": name,
        "imp": imp,
        "fid": fid,
        "sanity": sanity,
        "methods": methods,
        "examples": examples,
        "phi": phi_c,
        "vals": vals,
        "names": ex.names,
        "hours": np.array(hours),
        "outs": np.array(outs),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS))
    ap.add_argument("--n-explain", type=int, default=300)
    ap.add_argument("--n-bg", type=int, default=32)
    ap.add_argument("--n-compare", type=int, default=60)
    ap.add_argument("--n-random", type=int, default=60)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = REPO_ROOT / args.out
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    res = []
    for r in args.runs:
        rd = REPO_ROOT / r
        if not (rd / "checkpoints" / "final.pt").exists():
            print(f"skip {r}: no checkpoint")
            continue
        res.append(study(rd, args, np.random.default_rng(0)))
    if not res:
        return 1
    tabs = {
        k: pd.concat([r[k] for r in res], ignore_index=True)
        for k in ("imp", "fid", "sanity", "methods")
    }
    tabs["imp"].to_csv(out / "tables" / "month8_importance.csv", index=False)
    tabs["fid"].to_csv(out / "tables" / "month8_fidelity.csv", index=False)
    tabs["sanity"].to_csv(out / "tables" / "month8_sanity.csv", index=False)
    tabs["methods"].to_csv(out / "tables" / "month8_methods.csv", index=False)
    (out / "tables" / "month8_examples.json").write_text(
        json.dumps([e for r in res for e in r["examples"]], indent=2), encoding="utf-8"
    )
    with pd.option_context(
        "display.width", 220, "display.max_colwidth", 70, "display.max_rows", 200
    ):
        print(tabs["imp"].round(3).to_string(index=False))
        print(tabs["fid"][tabs["fid"].k <= 8].round(3).to_string(index=False))
        print(tabs["sanity"].round(4).to_string(index=False))
        print(tabs["methods"].round(3).to_string(index=False))
    for r in res:
        for e in r["examples"][:3]:
            print("-", e["text"])

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(res), figsize=(7 * len(res), 5), squeeze=False)
    for ax, r in zip(axes[0], res):
        d = r["imp"].iloc[::-1]
        ax.barh(d.feature, d.mean_abs_pts, color="C0")
        ax.set_xlabel("mean |attribution| on expected curtailment (points of the range)")
        ax.set_title(r["name"], fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "figures" / "month8_importance.png", dpi=160)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for r, c in zip(res, ("C0", "C1")):
        f = r["fid"]
        for rk, ls in (("shap", "-"), ("random", ":")):
            d = f[f.ranking == rk]
            axes[0].plot(
                d.k,
                100 * d.agree,
                ls,
                color=c,
                marker="o" if rk == "shap" else None,
                label=f"{r['name']}, {rk} ranking",
            )
            axes[1].plot(d.k, 100 * d.del_change, ls, color=c, marker="o" if rk == "shap" else None)
    axes[0].axhline(90, color="r", lw=0.8)
    axes[0].set_xlabel("k feature groups kept")
    axes[0].set_ylabel("same action as the full policy (%)")
    axes[0].legend(fontsize=7, loc="lower right")
    axes[1].set_xlabel("k feature groups removed")
    axes[1].set_ylabel("change of expected curtailment (points)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "month8_fidelity.png", dpi=160)

    r = res[0]
    j = int(np.argmax(r["outs"]))
    a = 100 * r["phi"][j]
    order = np.argsort(np.abs(a))
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(
        [f"{r['names'][g]} = {r['vals'][j][g]:.2f}" for g in order],
        a[order],
        color=["C3" if v > 0 else "C0" for v in a[order]],
    )
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("contribution to expected curtailment (points of the range)")
    ax.set_title(f"{r['name']}" + chr(10) + f"one decision at hour {r['hours'][j]}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "figures" / "month8_local_example.png", dpi=160)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
