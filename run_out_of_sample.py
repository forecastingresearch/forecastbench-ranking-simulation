#!/usr/bin/env python
"""Run the out-of-sample test of the bootstrap standard errors (Phase 2).

Examples:
    python run_out_of_sample.py --n-jobs 6
    python run_out_of_sample.py --tables 1 2 3 --n-jobs 6
    python run_out_of_sample.py --tables 2 --use-saved

Makes the tables of the Phase 2 write-up (all of them by default). The tables come from
three runs of the test, and each run is done only if one of its tables is asked for:

    main          Tables 1-5  rounds 1 to t against round t+1, from the first round
    equal_length  Table 6     rounds 1 to t against the next t, from every first round
    every_start   Table 7     rounds 1 to t against round t+1, from every first round

Prints the tables and saves them to <results folder>/B<B>/table_<number>.csv, and each
run's z values and settings to <results folder>/B<B>/<run>/.
"""

import argparse
import json
import os
import sys
from dataclasses import asdict

sys.path.append("src")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cluster_bootstrap import MARKET_SOURCES  # noqa: E402
from out_of_sample import OutOfSampleConfig, run_out_of_sample  # noqa: E402

# =====================================================
# GLOBAL CONFIGURATION (each can be overridden on the command line)
# =====================================================
N_BOOT = 500  # B: bootstrap replications per test and method
T_START = "2025-03-02"  # first round
AS_OF = "2026-12-27"  # date for production's 50-day round rule, as in the write-up
MIN_SOURCE_QUESTIONS = 10  # for the by-source results
N_JOBS = 1  # tests run in parallel
RANDOM_SEED = 20251207

DATA_DIR = "./data/raw/forecastbench-processed-forecast-sets"
RESULTS_FOLDER = "./data/results/out_of_sample"

# =====================================================
# RUNS (OutOfSampleConfig fields that differ from the main specification)
# =====================================================
RUNS = {
    "main": {},
    "equal_length": {
        "every_start": True,
        "equal_periods": True,
        "t_min": 1,
        "by_source": False,
    },
    "every_start": {"every_start": True, "t_min": 1, "by_source": False},
}

# =====================================================
# TABLES
# =====================================================
SCORES = {"overall": "Overall", "dataset": "Dataset", "market": "Market"}
METHODS = {"production": "Production", "question": "Question-level"}
ROUND_POOLS = ((1, 10), (11, 20), (21, np.inf))


def row_groups(z: pd.DataFrame, rounds: str):
    """(label, z values) per row: pools of the `rounds` column, then all pooled."""
    actual = z[~z["baseline"]]
    for low, high in ROUND_POOLS:
        pool = actual[actual[rounds].between(low, high)]
        if len(pool):
            last = min(high, actual[rounds].max())
            yield f"{low}+" if high == np.inf else f"{low} to {last}", pool
    yield "All, pooled", actual
    yield "All, pooled, baselines included", z


def n_comparisons(z: pd.DataFrame) -> int:
    """Number of model score comparisons (each has a z value per score and method)."""
    return int(((z["score"] == "overall") & (z["method"] == "question")).sum())


def by_score_and_method(z: pd.DataFrame, cell) -> dict:
    """cell(z values) for every score and method, keyed by column heading."""
    groups = dict(list(z.groupby(["score", "method"])))
    return {
        (SCORES[s], METHODS[m]): cell(groups[s, m]) for s in SCORES for m in METHODS
    }


def coverage(z: pd.DataFrame) -> str:
    return f"{100 * z['inside'].mean():.1f}"


def sd_and_coverage(z: pd.DataFrame) -> str:
    return f"{z['z'].std():.2f} ({100 * z['inside'].mean():.0f}%)"


def coverage_table(z: pd.DataFrame) -> pd.DataFrame:
    """Tables 1, 6 and 7: coverage by number of earlier rounds."""
    rows = {}
    for label, group in row_groups(z, "t"):
        rows[label] = {("", "Model score comparisons"): n_comparisons(group)}
        rows[label].update(by_score_and_method(group, coverage))
    return pd.DataFrame.from_dict(rows, orient="index")


def mean_variances(z: pd.DataFrame) -> pd.DataFrame:
    """Average variance parts and squared difference, per score and method."""
    parts = pd.DataFrame(
        {
            "score": z["score"],
            "method": z["method"],
            "training": z["var_rounds_1_to_t"],
            "oos": z["var_test_period"],
            "covariance": -2 * z["covariance"],
            "actual": (z["score_rounds_1_to_t"] - z["score_test_period"]) ** 2,
        }
    )
    parts["total"] = parts["training"] + parts["oos"] + parts["covariance"]
    return parts.groupby(["score", "method"]).mean()


def se_ratio_table(z: pd.DataFrame) -> pd.DataFrame:
    """Table 2: question-level SE divided by production SE."""
    rows = {}
    for label, group in row_groups(z, "n_rounds_1_to_t"):
        rows[label] = {("", "Model score comparisons"): n_comparisons(group)}
        variances = mean_variances(group)
        for s, name in SCORES.items():
            question = variances.loc[(s, "question")]
            ratio = np.sqrt(question / variances.loc[(s, "production")])
            share = question["oos"] / (question["training"] + question["oos"])
            rows[label][name, "Training SE"] = f"{ratio['training']:.2f}"
            rows[label][name, "OOS SE"] = f"{ratio['oos']:.2f}"
            rows[label][name, "Difference SE"] = f"{ratio['total']:.2f}"
            rows[label][name, "OOS share of variance"] = f"{100 * share:.0f}%"
    return pd.DataFrame.from_dict(rows, orient="index")


def variance_table(z: pd.DataFrame) -> pd.DataFrame:
    """Table 3: parts of the variance of the difference (0.0001 squared points)."""
    v = 1e4 * mean_variances(z[~z["baseline"]])
    v["unexplained"] = v["actual"] - v["total"]
    rows = {
        "training": "Training score",
        "oos": "OOS score",
        "covariance": "-2 x covariance",
        "total": "Total (SE squared)",
        "actual": "Actual squared difference",
        "unexplained": "Not explained by the SE",
    }
    columns = {
        (SCORES[s], METHODS[m]): v.loc[(s, m), list(rows)].map("{:.2f}".format)
        for s in SCORES
        for m in METHODS
    }
    return pd.DataFrame(columns).rename(index=rows)


def source_table(z: pd.DataFrame) -> pd.DataFrame:
    """Table 4: SD of z and coverage, by question source."""
    z = z[~z["baseline"] & ~z["score"].isin(SCORES)]
    rows = {}
    for source, group in z.groupby("score"):
        question_type = "Market" if source in MARKET_SOURCES else "Dataset"
        rows[question_type, source] = {
            "OOS rounds": group["first_test_round"].nunique(),
            "z values": (group["method"] == "question").sum(),
            **{METHODS[m]: sd_and_coverage(g) for m, g in group.groupby("method")},
        }
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def forecaster_table(z: pd.DataFrame) -> pd.DataFrame:
    """Table 5: SD of z and coverage, by type of forecaster."""
    z = z[~z["baseline"]]
    llm_run = z["model_pk"].str.startswith("ForecastBench_")
    rows = {}
    for label, group in (
        ("ForecastBench LLM runs", z[llm_run]),
        ("External submissions", z[~llm_run]),
    ):
        rows[label] = {
            ("", "Models"): group["model_pk"].nunique(),
            ("", "z values"): n_comparisons(group),
            **by_score_and_method(group, sd_and_coverage),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


# Table number: (run, function, title)
TABLES = {
    1: ("main", coverage_table, "Coverage (%), by training rounds"),
    2: (
        "main",
        se_ratio_table,
        "Question-level SE / production SE, by training rounds the model took part in",
    ),
    3: (
        "main",
        variance_table,
        "Parts of the variance of the training-OOS difference (0.0001 squared points)",
    ),
    4: ("main", source_table, "SD of z (coverage), by question source"),
    5: ("main", forecaster_table, "SD of z (coverage), by type of forecaster"),
    6: (
        "equal_length",
        coverage_table,
        "Coverage (%), equal training and OOS periods, by rounds per period",
    ),
    7: (
        "every_start",
        coverage_table,
        "Coverage (%), every first round, by training rounds",
    ),
}

# =====================================================
# DRIVER
# =====================================================


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--tables",
        type=int,
        nargs="+",
        default=list(TABLES),
        choices=list(TABLES),
        help="tables to make (default: all)",
    )
    p.add_argument(
        "--use-saved",
        action="store_true",
        help="make the tables from the z values of an earlier run",
    )
    p.add_argument("--B", type=int, default=N_BOOT, help="bootstrap replications")
    p.add_argument(
        "--min-source-questions",
        type=int,
        default=MIN_SOURCE_QUESTIONS,
        help="fewest questions from a source, in the test period and before it, for "
        "a by-source result",
    )
    p.add_argument("--t-start", default=T_START, help="first round (YYYY-MM-DD)")
    p.add_argument("--n-jobs", type=int, default=N_JOBS)
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--results-folder", default=RESULTS_FOLDER)
    p.add_argument(
        "--as-of",
        default=AS_OF,
        help=f"date for production's 50-day round rule (default: {AS_OF})",
    )
    return p.parse_args()


def get_z_values(run: str, args, folder: str) -> pd.DataFrame:
    """Do one run of the test and save it, or load it with --use-saved."""
    config = OutOfSampleConfig(
        data_dir=args.data_dir,
        t_start=args.t_start,
        n_boot=args.B,
        min_source_questions=args.min_source_questions,
        as_of=args.as_of,
        seed=args.seed,
        n_jobs=args.n_jobs,
        **RUNS[run],
    )
    settings = asdict(config)
    z_path = os.path.join(folder, run, "z_values.csv")
    config_path = os.path.join(folder, run, "config.json")
    if args.use_saved:
        with open(config_path) as f:
            saved = json.load(f)
        changed = [
            k
            for k in settings
            if k not in ("data_dir", "n_jobs") and saved.get(k) != settings[k]
        ]
        if changed:
            raise ValueError(f"{config_path} has different settings: {changed}")
        z = pd.read_csv(z_path)
    else:
        print(f"\nRun {run}")
        z = run_out_of_sample(config)
        os.makedirs(os.path.join(folder, run), exist_ok=True)
        z.to_csv(z_path, index=False)
        with open(config_path, "w") as f:
            json.dump(settings, f, indent=2)
    # Always 0, Always 1, Naive Forecaster and Random Uniform
    z["baseline"] = z["model_pk"].str.startswith("ForecastBench_ForecastBench_")
    z["inside"] = z["z"].abs() <= 1.96
    return z


def main():
    args = parse_args()
    folder = os.path.join(args.results_folder, f"B{args.B}")
    z_values = {}
    for number in sorted(set(args.tables)):
        run, make_table, title = TABLES[number]
        if run not in z_values:
            z_values[run] = get_z_values(run, args, folder)
        table = make_table(z_values[run])
        table.to_csv(os.path.join(folder, f"table_{number}.csv"))
        print(f"\nTable {number}. {title}\n{table.to_string()}")
    print(f"\nSaved to {folder}/")


if __name__ == "__main__":
    main()
