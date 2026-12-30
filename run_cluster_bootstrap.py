#!/usr/bin/env python
"""Run the cluster-bootstrap coverage study (Draft Workplan, Phase 1, Proposal 1).

Examples:
    python run_cluster_bootstrap.py --list-rounds
    python run_cluster_bootstrap.py --B 20 --W 10 --R 3 --t-start 2026-07-19
    python run_cluster_bootstrap.py --scenarios main balanced_block --n-jobs 8
    python run_cluster_bootstrap.py --R 3 5 7 --B 500 1000 --W 1000 --n-jobs 16

Several --R and --B values run every combination. Each run is saved to its own
folder (R<R>_B<B>_W<W>[_refit]) and all runs go into one Excel workbook: a summary
tab and one tab of model-level results per run.
"""

import argparse
import itertools
import json
import os
import shutil
import sys

sys.path.append("src")
import pandas as pd  # noqa: E402

from cluster_bootstrap import (  # noqa: E402
    ARMS,
    INTERVAL_METHODS,
    SCORE_TYPES,
    StudyConfig,
    eligible_rounds,
    list_rounds,
    load_block,
    run_coverage_study,
    select_block,
)

# =====================================================
# GLOBAL CONFIGURATION (each can be overridden on the command line)
# =====================================================
N_BOOT = 1000  # B: bootstrap replications per world and arm
N_WORLDS = 1000  # W: number of worlds
N_ROUNDS = 5  # R: number of consecutive rounds in the block
T_START = "2025-03-02"  # T_start: first round of the block
N_JOBS = 1  # worlds run in parallel
RANDOM_SEED = 20251207

DATA_DIR = "./data/raw/forecastbench-processed-forecast-sets"
RESULTS_FOLDER = "./data/results/cluster_bootstrap"
WORKBOOK_NAME = "cluster_bootstrap_results.xlsx"

# Calibration summary: models left out (Always 0.5 is the rescale anchor, so its
# score never varies and its intervals have zero width)
SUMMARY_EXCLUDED_MODELS = ("Always 0.5",)

# If True, delete existing output in RESULTS_FOLDER before running
CLEANUP_OUTPUT = False

# =====================================================
# SCENARIOS
# =====================================================
# "main" is the main plan. The others are the sensitivities in the workplan; each
# overrides StudyConfig fields. Block sensitivities (step 1: when and how many
# rounds) are set with --t-start and --R.
SCENARIOS = {
    "main": {
        "description": "Main plan: draw by question source, to the forecast target",
    },
    "balanced_block": {
        "description": "Step 1: only models present in every round of the block",
        "balanced_block": True,
    },
    "type_strata": {
        "description": "Step 2: draw by dataset/market only, not by source",
        "strata": "type",
    },
    "no_strata": {
        "description": "Step 2: one stratum (no source or dataset/market split)",
        "strata": "none",
    },
    "fixed_questions": {
        "description": "Steps 2, 4-5: draw a fixed number of questions (or arm units)",
        "target": "questions",
    },
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--B", type=int, nargs="+", default=[N_BOOT], help="replications per world"
    )
    p.add_argument("--W", type=int, default=N_WORLDS, help="number of worlds")
    p.add_argument(
        "--R", type=int, nargs="+", default=[N_ROUNDS], help="consecutive rounds"
    )
    p.add_argument("--t-start", default=T_START, help="first round (YYYY-MM-DD)")
    p.add_argument("--scenarios", nargs="+", default=["main"], choices=list(SCENARIOS))
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    p.add_argument(
        "--score-types",
        nargs="+",
        default=list(SCORE_TYPES),
        choices=list(SCORE_TYPES),
    )
    p.add_argument("--n-jobs", type=int, default=N_JOBS)
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--results-folder", default=RESULTS_FOLDER)
    p.add_argument(
        "--refit-difficulty",
        action="store_true",
        help="re-fit the difficulty model in every world and replication (slow)",
    )
    p.add_argument(
        "--as-of",
        default=None,
        help="date for production's 50-day round rule (default: today)",
    )
    p.add_argument(
        "--all-rounds",
        action="store_true",
        help="skip production's round eligibility rules",
    )
    p.add_argument(
        "--list-rounds", action="store_true", help="print available rounds and exit"
    )
    return p.parse_args()


def make_config(args, overrides: dict, n_rounds: int, n_boot: int) -> StudyConfig:
    fields = {k: v for k, v in overrides.items() if k != "description"}
    return StudyConfig(
        data_dir=args.data_dir,
        t_start=args.t_start,
        n_rounds=n_rounds,
        n_worlds=args.W,
        n_boot=n_boot,
        arms=tuple(args.arms),
        score_types=tuple(args.score_types),
        apply_round_eligibility=not args.all_rounds,
        as_of=args.as_of,
        refit_difficulty=args.refit_difficulty,
        seed=args.seed,
        n_jobs=args.n_jobs,
        **fields,
    )


def run_label(scenario: str, config: StudyConfig) -> str:
    """Short label for one run, used for its folder and its workbook tab."""
    label = f"R{config.n_rounds}_B{config.n_boot}_W{config.n_worlds}"
    if config.refit_difficulty:
        label += "_refit"
    return label if scenario == "main" else f"{scenario}_{label}"


def save_results(name: str, description: str, results: dict, folder: str) -> None:
    os.makedirs(folder, exist_ok=True)
    results["summary"].to_csv(f"{folder}/summary_{name}.csv", index=False)
    results["coverage_wide"].to_csv(f"{folder}/coverage_wide_{name}.csv", index=False)
    results["world_intervals"].to_csv(
        f"{folder}/world_intervals_{name}.csv.gz", index=False
    )
    results["world_tracking"].to_csv(
        f"{folder}/world_tracking_{name}.csv.gz", index=False
    )
    with open(f"{folder}/config_{name}.json", "w") as f:
        json.dump(
            {"scenario": name, "description": description, **results["block_info"]},
            f,
            indent=2,
        )


def model_table(summary: pd.DataFrame) -> pd.DataFrame:
    """One row per model (and score type): truth, then coverage and mean interval
    width for every arm x method, then miss rates and run tracking."""
    keys = ["model_pk", "score_type"]
    lead_cols = [
        "model",
        "organization",
        "external_submission",
        "forecastbench_llm",
        "forecastbench_comparison_model",
        "n_rounds_present",
        "full_data_n_questions",
        "full_data_n_questions_dataset",
        "full_data_n_questions_market",
        "truth",
        "n_worlds",
        "n_worlds_no_dataset_or_market",
    ]
    lead = summary.groupby(keys)[lead_cols].first()
    wide = summary.pivot_table(
        index=keys,
        columns=["arm", "method"],
        values=[
            "coverage",
            "mean_width",
            "miss_rate_truth_below",
            "miss_rate_truth_above",
            "mean_world_estimate",
        ],
        dropna=False,
    )
    order = ["coverage", "mean_width", "miss_rate_truth_below", "miss_rate_truth_above"]
    cols = [c for v in order for c in wide.columns if c[0] == v]
    est = wide["mean_world_estimate"].T.groupby(level="arm").first().T
    est.columns = [f"mean_world_estimate_{a}" for a in est.columns]
    wide = wide[cols]
    wide.columns = [f"{v}_{a}_{m}" for v, a, m in wide.columns]
    out = lead.join(wide).join(est).reset_index()
    return out.sort_values(["score_type", "truth"], ascending=[True, False])


def calibration_summary(runs: dict) -> pd.DataFrame:
    """Coverage across models: mean, 5th, 50th and 95th percentile per run x arm x
    interval method."""
    rows = []
    for label, (config, summary) in runs.items():
        s = summary[~summary["model"].isin(SUMMARY_EXCLUDED_MODELS)]
        for (st, arm, method), d in s.groupby(["score_type", "arm", "method"]):
            c = d["coverage"].dropna()
            rows.append(
                {
                    "sensitivity": label,
                    "R": config.n_rounds,
                    "B": config.n_boot,
                    "W": config.n_worlds,
                    "refit_difficulty": config.refit_difficulty,
                    "score_type": st,
                    "arm": arm,
                    "method": method,
                    "n_models": len(c),
                    "mean": c.mean(),
                    "p5": c.quantile(0.05),
                    "median": c.median(),
                    "p95": c.quantile(0.95),
                    "mean_width": d["mean_width"].mean(),
                }
            )
    out = pd.DataFrame(rows)
    out["method"] = pd.Categorical(out["method"], INTERVAL_METHODS)
    return out.sort_values(["sensitivity", "score_type", "arm", "method"])


def write_workbook(runs: dict, path: str, t_start: str) -> None:
    notes = pd.DataFrame(
        {
            "item": [
                "T_start",
                "Summary tab",
                "Model tabs",
                "Coverage",
                "Excluded from summary",
                "Monte Carlo error",
                "Interval methods",
            ],
            "note": [
                t_start,
                "Coverage (calibration) across models, per run x arm x interval "
                "method: mean, 5th percentile, median, 95th percentile.",
                "One tab per run (R<rounds>_B<replications>_W<worlds>); one row per "
                "model; columns per arm x interval method.",
                "Share of worlds whose 95% interval contains the full-data score "
                "(Brier Index scale).",
                ", ".join(SUMMARY_EXCLUDED_MODELS)
                + " (rescale anchor: constant score, zero-width intervals).",
                "Standard error of one model's coverage near 0.95 is "
                "sqrt(0.95 * 0.05 / W).",
                "wald: estimate +/- 1.96 bootstrap SD. percentile: 2.5% and 97.5% "
                "quantiles. pivotal: 2 x estimate minus those quantiles. bca: "
                "bias-corrected and accelerated percentile; acceleration from a "
                "leave-one-unit-out jackknife over the arm's units in each world. "
                "studentized: bootstrap-t, estimate minus the 97.5% and 2.5% "
                "quantiles of (replicate - estimate) / replicate SE, times the "
                "world's SE; SEs by the delta method, treating the arm's units as "
                "independent within strata.",
            ],
        }
    )
    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        calibration_summary(runs).round(4).to_excel(
            xl, sheet_name="summary", index=False
        )
        notes.to_excel(xl, sheet_name="notes", index=False)
        for label, (_, summary) in runs.items():
            model_table(summary).round(4).to_excel(
                xl, sheet_name=label[:31], index=False
            )


def main():
    args = parse_args()

    if args.list_rounds:
        print("Rounds in data:", list_rounds(args.data_dir))
        if not args.all_rounds:
            print("Eligible rounds:", eligible_rounds(args.data_dir, args.as_of))
        return

    if CLEANUP_OUTPUT and os.path.isdir(args.results_folder):
        shutil.rmtree(args.results_folder)

    runs = {}
    for n_rounds in args.R:
        # Load each block once; B values and scenarios reuse it
        first = make_config(args, SCENARIOS[args.scenarios[0]], n_rounds, args.B[0])
        rounds = select_block(first)
        print(f"\nBlock (R={n_rounds}): {rounds}")
        print("Loading forecasts...")
        df_block = load_block(args.data_dir, rounds)
        n_models = df_block["model_pk"].nunique()
        print(f"Loaded {len(df_block):,} forecasts from {n_models} models")

        for name, n_boot in itertools.product(args.scenarios, args.B):
            scenario = SCENARIOS[name]
            config = make_config(args, scenario, n_rounds, n_boot)
            label = run_label(name, config)
            print(f"\n{'=' * 60}\nRun {label}: {scenario['description']}")
            print(
                f"R={config.n_rounds}, T_start={config.t_start}, "
                f"W={config.n_worlds}, B={config.n_boot}, "
                f"refit_difficulty={config.refit_difficulty}, arms={list(config.arms)}"
            )
            results = run_coverage_study(config, df_block=df_block)
            folder = os.path.join(args.results_folder, label)
            save_results(name, scenario["description"], results, folder)
            runs[label] = (config, results["summary"])

            cols = ["model", "score_type", "truth"] + [
                c for c in results["coverage_wide"].columns if c.startswith("coverage_")
            ]
            with pd.option_context("display.width", 200, "display.max_rows", 200):
                print(results["coverage_wide"][cols].round(3).to_string(index=False))
            print(f"Saved results to {folder}/")

    path = os.path.join(args.results_folder, WORKBOOK_NAME)
    write_workbook(runs, path, args.t_start)
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
