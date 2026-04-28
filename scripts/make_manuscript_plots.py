"""
make_manuscript_plots.py

Generate publication-ready (PDF + PNG) figures from an OSF run bundle.

Usage:
  python make_manuscript_plots.py --osf-bundle path/to/osf_results/<timestamp>/

This script expects the run layout produced by reproduce_osf.sh:
  <bundle>/runs/runs/robustness_suite/...
  <bundle>/runs/runs/rl_supervisor_domainrand_robustness/...
  <bundle>/runs/runs/rl_supervisor_domainrand/summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


COLS = [
    "case", "mass_scale", "damping_scale", "disturbance",
    "ITAE_mean", "ITAE_std", "IAE_mean", "IAE_std", "IU2_mean", "IU2_std",
    "sat_steps_mean", "sat_steps_std", "overshoot_abs_mean", "overshoot_abs_std",
    "T_mean", "T_std",
]


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_episode_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def save_fig(outdir: Path, stem: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(outdir / f"{stem}.pdf")
    plt.savefig(outdir / f"{stem}.png", dpi=300)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--osf-bundle", required=True, help="Path like osf_results/<timestamp>/")
    ap.add_argument("--outdir", default="manuscript_figures", help="Where to write figures")
    args = ap.parse_args()

    bundle = Path(args.osf_bundle).resolve()
    runs = bundle / "runs" / "runs"
    outdir = Path(args.outdir).resolve()

    # Nominal traces (from robustness suites)
    pid_nom = load_episode_csv(runs / "robustness_suite" / "nominal" / "episode_000.csv")
    rl_nom = load_episode_csv(runs / "rl_supervisor_domainrand_robustness" / "nominal" / "episode_000.csv")

    # Fig 1: depth response
    plt.figure(figsize=(6.4, 3.6))
    plt.plot(pid_nom["t"], pid_nom["z"], label="PID-PSO")
    plt.plot(rl_nom["t"], rl_nom["z"], label="RL supervisor")
    plt.plot(pid_nom["t"], pid_nom["z_ref"], label="reference", linestyle="--")
    plt.xlabel("Time (s)")
    plt.ylabel("Depth z (m)")
    plt.legend(frameon=False)
    save_fig(outdir, "fig_nominal_depth_response")

    # Fig 2: control u with saturation markers
    plt.figure(figsize=(6.4, 3.6))
    plt.plot(pid_nom["t"], pid_nom["u"], label="PID-PSO")
    plt.plot(rl_nom["t"], rl_nom["u"], label="RL supervisor")

    pid_sat = pid_nom[pid_nom["saturated"] > 0.5]
    rl_sat = rl_nom[rl_nom["saturated"] > 0.5]
    plt.scatter(pid_sat["t"][::20], pid_sat["u"][::20], s=10, marker="x", label="PID-PSO (sat.)")
    plt.scatter(rl_sat["t"][::20], rl_sat["u"][::20], s=10, marker="o",
                label="RL (sat.)", facecolors="none")

    plt.xlabel("Time (s)")
    plt.ylabel("Control u")
    plt.legend(frameon=False, ncol=2)
    save_fig(outdir, "fig_nominal_control_u")

    # Robustness summaries
    pid_summ = load_json(runs / "robustness_suite" / "robustness_summary.json")
    rl_summ = load_json(runs / "rl_supervisor_domainrand_robustness" / "robustness_summary.json")
    df_pid = pd.DataFrame(pid_summ["summary_table"], columns=COLS)
    df_rl = pd.DataFrame(rl_summ["summary_table"], columns=COLS)

    order = df_pid["case"].tolist()
    x = np.arange(len(order))
    w = 0.38

    # Fig 3: ITAE by case
    plt.figure(figsize=(7.2, 3.6))
    plt.bar(x - w / 2, df_pid.set_index("case").loc[order, "ITAE_mean"].values, width=w, label="PID-PSO")
    plt.bar(x + w / 2, df_rl.set_index("case").loc[order, "ITAE_mean"].values, width=w, label="RL supervisor")
    plt.xticks(x, order, rotation=25, ha="right")
    plt.ylabel("ITAE")
    plt.legend(frameon=False)
    save_fig(outdir, "fig_robustness_itae_by_case")

    # Fig 4: saturation by case
    plt.figure(figsize=(7.2, 3.6))
    plt.bar(x - w / 2, df_pid.set_index("case").loc[order, "sat_steps_mean"].values, width=w, label="PID-PSO")
    plt.bar(x + w / 2, df_rl.set_index("case").loc[order, "sat_steps_mean"].values, width=w, label="RL supervisor")
    plt.xticks(x, order, rotation=25, ha="right")
    plt.ylabel("Saturation steps (count)")
    plt.legend(frameon=False)
    save_fig(outdir, "fig_robustness_saturation_by_case")

    # Fig 5: RL training curve
    rl_train = load_json(runs / "rl_supervisor_domainrand" / "summary.json")
    train = pd.DataFrame(
        rl_train["train"],
        columns=["episode", "mass_scale", "damping_scale", "disturbance", "ITAE", "IAE", "IU2", "sat_steps"],
    ).sort_values("episode").reset_index(drop=True)
    best = train["ITAE"].cummin()

    plt.figure(figsize=(7.2, 3.6))
    plt.plot(train["episode"], train["ITAE"], label="ITAE per episode")
    plt.plot(train["episode"], best, label="Best-so-far ITAE")
    plt.xlabel("Training episode")
    plt.ylabel("ITAE (domain-rand)")
    plt.legend(frameon=False)
    save_fig(outdir, "fig_rl_training_itae")

    # Export robustness comparison table (CSV)
    merged = df_pid.merge(df_rl, on="case", suffixes=("_pid", "_rl"))
    for m in ["ITAE_mean", "IAE_mean", "IU2_mean", "sat_steps_mean", "overshoot_abs_mean", "T_mean"]:
        merged[f"{m}_delta_pct"] = 100 * (merged[f"{m}_rl"] - merged[f"{m}_pid"]) / merged[f"{m}_pid"]

    out_csv = outdir / "table_robustness_comparison.csv"
    merged[[
        "case",
        "ITAE_mean_pid", "ITAE_mean_rl", "ITAE_mean_delta_pct",
        "IU2_mean_pid", "IU2_mean_rl", "IU2_mean_delta_pct",
        "sat_steps_mean_pid", "sat_steps_mean_rl", "sat_steps_mean_delta_pct",
        "overshoot_abs_mean_pid", "overshoot_abs_mean_rl",
    ]].to_csv(out_csv, index=False)

    print(f"Wrote figures to: {outdir}")
    print(f"Wrote table to:   {out_csv}")


if __name__ == "__main__":
    main()
