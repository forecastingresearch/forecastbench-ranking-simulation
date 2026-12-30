"""Coverage study for model-level bootstrap confidence intervals.

Draft Workplan, Phase 1, Proposal 1.

Double (iterated) bootstrap on real multi-round ForecastBench data:

1. Take R consecutive tournament rounds starting at T_start (the "block").
2. Count the forecasts to draw (question x round x horizon units) from each question
   source (acled, fred, metaculus, ...). Each source holds only dataset or only
   market questions, so this also fixes the dataset/market split.
3. Score every model on the full block with production's filtering and scoring
   rules, on the Brier Index scale: overall, and on dataset and market questions
   alone. These full-data scores are the "truth".
4. Outer bootstrap: make W worlds by drawing whole questions (all rounds and
   horizons in the block) with replacement from each source until the source's
   step-2 target is reached.
5. Inner bootstrap: in each world, run B replications for each arm (resampling unit):
   question, question x round, question x horizon, and production's unit
   (question x round x horizon). Units are drawn within each source, and within each
   round and source for production's unit, as in production. Build Wald, percentile,
   pivotal, BCa and studentized (bootstrap-t) 95% intervals. BCa's acceleration comes
   from a leave-one-unit-out jackknife over the arm's resampling units in the world; the
   studentized interval uses a delta-method standard error that treats the arm's
   units as independent (stratified), computed in the world and in every
   replication.
6. Record, per model and score (overall, dataset, market), how often each interval
   covers the truth.

By default the dataset difficulty model (question fixed effects) is fit once, on the
full block, and those effects are reused in every world and replication; market
difficulty is the Imputed Forecaster's Brier score, which needs no fit. Each score is
then a weighted mean of per-forecast adjusted Brier scores, so replications reduce to
matrix products. Set `refit_difficulty=True` to re-fit production's regression on
every world and replication instead (slow; for checking).

The entry point is `run_coverage_study`; `run_cluster_bootstrap.py` calls it.
"""

import glob
import json
import os
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from statistics import NormalDist
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyfixest as pf
from tqdm import tqdm

from model_release_dates import MODEL_RELEASE_DATES
from ranking_sim import brier_score

# =====================================================
# Production constants (forecastbench repo, src/leaderboard/main.py)
# =====================================================
BENCHMARK_NAME = "ForecastBench"
IMPUTED_CUTOFF_PCT = 5
MIN_DAYS = 50
MIN_NUM_DATASET_QUESTIONS = 225
MIN_NUM_MARKET_QUESTIONS = 50
MODEL_RELEASE_DAYS_CUTOFF = 365

ALWAYS_05_MODEL = "Always 0.5"
IMPUTED_MODEL = "Imputed Forecaster"
NAIVE_MODEL = "Naive Forecaster"
ENSEMBLE_COMPARISON_MODELS = (
    "LLM Crowd (gpt-4o, claude-3.5-sonnet, gemini-1.5-pro) geometric mean log odds "
    "with news",
    "LLM Crowd (gpt-4o, claude-3.5-sonnet, gemini-1.5-pro) geometric mean with news",
    "LLM Crowd (gpt-4o, claude-3.5-sonnet, gemini-1.5-pro) median with news",
)
# Models left out of the dataset difficulty regression
FE_DROPPED_MODELS = (
    "Always 0",
    "Always 1",
    ALWAYS_05_MODEL,
    "Random Uniform",
    IMPUTED_MODEL,
    *ENSEMBLE_COMPARISON_MODELS,
)
# The same baselines as production identity keys (the "model_pk" column)
IMPUTED_MODEL_KEY = f"{BENCHMARK_NAME}_{BENCHMARK_NAME}_{IMPUTED_MODEL}"

# Sources of market questions; all other sources are dataset questions
MARKET_SOURCES = ["manifold", "infer", "metaculus", "polymarket", "kalshi"]
ALWAYS_05_MODEL_KEY = f"{BENCHMARK_NAME}_{BENCHMARK_NAME}_{ALWAYS_05_MODEL}"
# Forecast variants whose prompt had no context; production no longer scores them
VARIANTS_WITHOUT_CONTEXT = ("zero-shot", "scratchpad")

# Legacy ForecastBench LLM names ("<Base> (<variant label>)") map to the base model's
# default run "<base lowercased>-run-variant-01", except for these
# (forecastbench repo, src/leaderboard/llm_identities.py).
LEGACY_MODEL_RUN_EXCEPTIONS = {("OpenAI", "GPT-4o"): "gpt-4o-2024-05-13-run-variant-01"}
LEGACY_WEB_SEARCH_MODEL_RUNS = {
    ("OpenAI", "GPT-4o-2024-11-20"): "gpt-4o-2024-11-20-run-variant-02"
}

# =====================================================
# Study options
# =====================================================
ARMS = ("question", "question_round", "question_horizon", "production")
INTERVAL_METHODS = ("wald", "percentile", "pivotal", "bca", "studentized")
SCORE_TYPES = ("dataset", "market", "overall")
STRATA_OPTIONS = ("source", "type", "none")
TARGET_OPTIONS = ("forecasts", "questions")
Z_975 = 1.959963984540054


@dataclass
class StudyConfig:
    """Options for one coverage study (one scenario)."""

    data_dir: str  # folder with <due date>/<file>.json processed forecast sets
    t_start: str  # T_start: first round (forecast due date, YYYY-MM-DD)
    n_rounds: int  # R: number of consecutive rounds
    n_worlds: int  # W: number of worlds (outer bootstrap)
    n_boot: int  # B: replications per world and arm (inner bootstrap)
    # Step 2 / 4-5 sensitivities
    strata: str = "source"  # "source", "type" (dataset vs market), or "none"
    target: str = "forecasts"  # draw until "forecasts" or a fixed number of "questions"
    # Step 1 sensitivity: keep only models present in every round of the block
    balanced_block: bool = False
    arms: Tuple[str, ...] = ARMS
    methods: Tuple[str, ...] = INTERVAL_METHODS
    score_types: Tuple[str, ...] = SCORE_TYPES
    # Production's round rules: >= MIN_DAYS old on `as_of` (default: today) and the
    # Naive Forecaster has enough resolved questions
    apply_round_eligibility: bool = True
    as_of: Optional[str] = None
    # Fewest valid replications needed to form an interval
    min_valid_reps: int = 2
    # False: fit the dataset difficulty model once, on the full block (fast).
    # True: re-fit it on every world and replication, as production would (slow).
    refit_difficulty: bool = False
    seed: int = 20251207
    n_jobs: int = 1

    def validate(self):
        if self.strata not in STRATA_OPTIONS:
            raise ValueError(f"strata must be one of {STRATA_OPTIONS}")
        if self.target not in TARGET_OPTIONS:
            raise ValueError(f"target must be one of {TARGET_OPTIONS}")
        bad = set(self.arms) - set(ARMS)
        if bad:
            raise ValueError(f"Unknown arms {bad}; choose from {ARMS}")
        bad = set(self.methods) - set(INTERVAL_METHODS)
        if bad:
            raise ValueError(f"Unknown methods {bad}; choose from {INTERVAL_METHODS}")
        bad = set(self.score_types) - set(SCORE_TYPES)
        if bad:
            raise ValueError(f"Unknown score types {bad}; choose from {SCORE_TYPES}")
        if min(self.n_rounds, self.n_worlds, self.n_boot) < 1:
            raise ValueError("R, W and B must be at least 1")


# =====================================================
# Loading data with production's filters
# =====================================================


def list_rounds(data_dir: str) -> List[str]:
    """Forecast due dates that have a folder in data_dir, sorted."""
    pattern = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    return sorted(
        d
        for d in os.listdir(data_dir)
        if pattern.match(d) and os.path.isdir(os.path.join(data_dir, d))
    )


def _read_file(path: str) -> Tuple[dict, pd.DataFrame]:
    with open(path) as f:
        data = json.load(f)
    meta = {k: v for k, v in data.items() if k != "forecasts"}
    return meta, pd.DataFrame(data["forecasts"])


def _is_combo(df: pd.DataFrame) -> pd.Series:
    is_list = df["id"].apply(lambda x: isinstance(x, (list, tuple)))
    has_direction = df["direction"].apply(
        lambda x: isinstance(x, (list, tuple)) and len(x) > 0
    )
    return is_list | has_direction


def _naive_file(data_dir: str, round_date: str) -> Optional[str]:
    """Path of the round's Naive Forecaster file."""
    name = f"{round_date}.ForecastBench.naive-forecaster.json"
    path = os.path.join(data_dir, round_date, name)
    if os.path.exists(path):
        return path
    for path in sorted(glob.glob(os.path.join(data_dir, round_date, "*.json"))):
        meta, _ = _read_file(path)
        is_fb = meta.get("organization") == BENCHMARK_NAME
        if is_fb and meta.get("model") == NAIVE_MODEL:
            return path
    return None


def eligible_rounds(data_dir: str, as_of: Optional[str] = None) -> List[str]:
    """Rounds production would score: old enough and with enough resolved questions."""
    as_of_date = date.fromisoformat(as_of) if as_of else date.today()
    cutoff = as_of_date - timedelta(days=MIN_DAYS)
    out = []
    for r in list_rounds(data_dir):
        if date.fromisoformat(r) > cutoff:
            continue
        path = _naive_file(data_dir, r)
        if path is None:
            continue
        _, df = _read_file(path)
        market = df["source"].isin(MARKET_SOURCES)
        resolved = df["resolved"].astype(bool)
        n_dataset = int((~market & resolved).sum())
        n_market = int((market & resolved).sum())
        if (
            n_dataset >= MIN_NUM_DATASET_QUESTIONS
            and n_market >= MIN_NUM_MARKET_QUESTIONS
        ):
            out.append(r)
    return out


def select_block(config: StudyConfig) -> List[str]:
    """R consecutive rounds starting at T_start."""
    rounds = (
        eligible_rounds(config.data_dir, config.as_of)
        if config.apply_round_eligibility
        else list_rounds(config.data_dir)
    )
    if config.t_start not in rounds:
        raise ValueError(
            f"T_start {config.t_start} is not an available round. Available: {rounds}"
        )
    i = rounds.index(config.t_start)
    block = rounds[i : i + config.n_rounds]
    if len(block) < config.n_rounds:
        raise ValueError(
            f"Only {len(block)} rounds from {config.t_start}; "
            f"asked for R={config.n_rounds}"
        )
    return block


def _model_identity(meta: dict) -> Optional[dict]:
    """Production's model identity (model_pk) and model type flags.

    None if production skips the file.
    """
    org = meta.get("organization")
    model_org = meta.get("model_organization")
    model = meta.get("model")
    external_submission = org != BENCHMARK_NAME
    forecastbench_llm = not external_submission and model_org != BENCHMARK_NAME
    # Baselines, human aggregates, ensembles
    forecastbench_comparison_model = not external_submission and not forecastbench_llm

    run_key, variant = None, None
    if forecastbench_llm:
        run_key, variant = meta.get("model_run_key"), meta.get("forecast_variant_key")
        if not (isinstance(run_key, str) and isinstance(variant, str)):
            run_key, variant = _legacy_llm_identity(model_org, model)
        if variant in VARIANTS_WITHOUT_CONTEXT:
            return None
        model_pk = f"{org}_{model_org}_{run_key}_{variant}"
    else:
        model_pk = f"{org}_{model_org}_{model}"
    return {
        "model_pk": model_pk,
        "model": model,
        "organization": org,
        "model_organization": model_org,
        "external_submission": external_submission,
        "forecastbench_llm": forecastbench_llm,
        "forecastbench_comparison_model": forecastbench_comparison_model,
        "model_run_key": run_key,
    }


def _legacy_llm_identity(model_org: str, model: str) -> Tuple[str, str]:
    """Map a legacy name like 'Claude-2.1 (zero shot)' to (run key, variant key)."""
    m = re.match(r"^(.*) \((.*)\)$", model)
    if m is None:
        raise KeyError(f"Unmapped ForecastBench LLM model: {(model_org, model)}")
    base, label = m.group(1), m.group(2)
    uses_web_search = label.endswith(" with web search")
    variant = label.replace(" with web search", "").replace(" ", "-").lower()
    if uses_web_search:
        if (model_org, base) not in LEGACY_WEB_SEARCH_MODEL_RUNS:
            raise KeyError(f"Unmapped ForecastBench LLM model: {(model_org, model)}")
        return LEGACY_WEB_SEARCH_MODEL_RUNS[(model_org, base)], variant
    run_key = LEGACY_MODEL_RUN_EXCEPTIONS.get(
        (model_org, base), f"{base.lower()}-run-variant-01"
    )
    return run_key, variant


def _release_dates(run_keys) -> Dict[str, date]:
    """Release dates of ForecastBench LLM runs, from src/model_release_dates.py."""
    keys = sorted(set(run_keys))
    missing = [k for k in keys if k not in MODEL_RELEASE_DATES]
    if missing:
        raise KeyError(
            f"No release date for model run keys {missing}. Add them to "
            "MODEL_RELEASE_DATES in src/model_release_dates.py."
        )
    return {k: MODEL_RELEASE_DATES[k] for k in keys}


def _process_file(
    meta: dict, df: pd.DataFrame, identity: dict, file_name: str
) -> Optional[pd.DataFrame]:
    """Production's per-file processing (get_df_info): filters and question keys."""
    df = df[~_is_combo(df)].copy()
    is_comparison = identity["forecastbench_comparison_model"]

    def over_imputed(d):
        return len(d) > 0 and d["imputed"].mean() * 100 > IMPUTED_CUTOFF_PCT

    if not is_comparison and over_imputed(df):
        return None
    market = df["source"].isin(MARKET_SOURCES)
    resolved = df["resolved"].astype(bool)
    if not is_comparison and (
        over_imputed(df[market]) or over_imputed(df[~market & resolved])
    ):
        return None
    df = df[(~market & resolved) | (market & resolved)].copy()
    if df.empty:
        return None

    due = pd.Timestamp(meta["forecast_due_date"][:10])
    df["forecast_due_date"] = meta["forecast_due_date"][:10]
    df["file"] = file_name
    df["source"] = df["source"].astype(str)
    df["id"] = df["id"].astype(str)
    df["question_type"] = np.where(
        df["source"].isin(MARKET_SOURCES), "market", "dataset"
    )
    horizon = (pd.to_datetime(df["resolution_date"].astype(str).str[:10]) - due).dt.days
    # Production keeps the number of days for market questions too; here they are -1,
    # since a market question has one forecast per round, whatever its horizon
    df["horizon"] = np.where(df["question_type"] == "dataset", horizon, -1).astype(int)
    df["base_q"] = df["source"] + "|" + df["id"]
    df["question_pk"] = df["forecast_due_date"] + "_" + df["base_q"]
    is_dataset = df["question_type"] == "dataset"
    df.loc[is_dataset, "question_pk"] += "_" + df.loc[is_dataset, "horizon"].astype(str)
    for k, v in identity.items():
        df[k] = v
    keep = [
        "model_pk",
        "model",
        "organization",
        "model_organization",
        "external_submission",
        "forecastbench_llm",
        "forecastbench_comparison_model",
        "model_run_key",
        "file",
        "forecast_due_date",
        "source",
        "id",
        "question_type",
        "horizon",
        "base_q",
        "question_pk",
        "forecast",
        "resolved_to",
    ]
    return df[keep]


def load_block(data_dir: str, rounds: List[str]) -> pd.DataFrame:
    """All scored forecasts in the block's rounds, after production's filters."""
    parts = []
    for r in rounds:
        for path in sorted(glob.glob(os.path.join(data_dir, r, "*.json"))):
            meta, df = _read_file(path)
            if not meta.get("leaderboard_eligible", True):
                continue
            identity = _model_identity(meta)
            if identity is None:
                continue
            processed = _process_file(meta, df, identity, os.path.basename(path))
            if processed is not None:
                parts.append(processed)
    df = pd.concat(parts, ignore_index=True)

    # Two files with the same identity in one round (e.g. two anonymous submissions
    # of one model) can't be told apart without production's team hashes, which the
    # processed files don't carry. Keep them as separate models, named by file.
    n_files = df.groupby(["forecast_due_date", "model_pk"])["file"].transform("nunique")
    if (n_files > 1).any():
        dup = df.loc[n_files > 1, ["forecast_due_date", "model_pk"]].drop_duplicates()
        warnings.warn(
            f"Same model identity in several files of a round, kept apart: "
            f"{dup.values.tolist()}",
            stacklevel=2,
        )
        df.loc[n_files > 1, "model_pk"] = (
            df.loc[n_files > 1, "model_pk"] + "#" + df.loc[n_files > 1, "file"]
        )

    # Production's model set for the dataset difficulty regression
    llm = df["forecastbench_llm"]
    release = _release_dates(df.loc[llm, "model_run_key"].dropna().unique())
    age = pd.Series(np.nan, index=df.index)
    age[llm] = (
        pd.to_datetime(df.loc[llm, "forecast_due_date"])
        - pd.to_datetime(df.loc[llm, "model_run_key"].map(release))
    ).dt.days
    df["model_age_at_due_date"] = age
    df["fe_eligible"] = (
        ~df["model"].isin(FE_DROPPED_MODELS)
        & ~df["external_submission"]
        & (
            (df["model_organization"] == BENCHMARK_NAME)
            | (df["model_age_at_due_date"] < MODEL_RELEASE_DAYS_CUTOFF)
        )
    )
    return df


# =====================================================
# Scoring (production's difficulty-adjusted Brier Index)
# =====================================================


def _mean_diff_adj_brier(
    df: pd.DataFrame,
    fe_mask_col: Optional[str] = None,
    question_fe_model: Optional[str] = None,
) -> pd.Series:
    """Mean difficulty-adjusted Brier score per model, as in production.

    The question effect is either the question fixed effect from
    brier ~ 1 | question + model estimated on the rows where fe_mask_col is True
    (dataset questions), or question_fe_model's Brier score on the question
    (market questions).
    """
    if len(df) == 0:
        return pd.Series(dtype="float64")
    df = df.assign(brier_score=brier_score(df))
    if question_fe_model is not None:
        ref = df[df["model_pk"] == question_fe_model]
        question_fixed_effect = ref.set_index("question_pk")["brier_score"].to_dict()
    else:
        df_fe = df[df[fe_mask_col].astype(bool)]
        mod = pf.feols("brier_score ~ 1 | question_pk + model_pk", data=df_fe)
        question_fixed_effect = mod.fixef()["C(question_pk)"]
    if len(question_fixed_effect) != df["question_pk"].nunique():
        raise ValueError(
            f"Estimated num. of question effects ({len(question_fixed_effect)}) "
            f"not equal to num. of questions ({df['question_pk'].nunique()})"
        )
    two_way_fixed_effects = df["brier_score"] - df["question_pk"].map(
        question_fixed_effect
    )
    return two_way_fixed_effects.groupby(df["model_pk"]).mean()


def score_models(df: pd.DataFrame) -> pd.DataFrame:
    """Production's scores on the Brier Index scale, indexed by model_pk.

    df needs: model_pk, question_pk (str), question_type, forecast, resolved_to,
    fe_eligible.
    Returns columns dataset, market, overall (NaN where a model lacks a question type).
    """
    dataset = _mean_diff_adj_brier(
        df[df["question_type"] == "dataset"], fe_mask_col="fe_eligible"
    )
    market = _mean_diff_adj_brier(
        df[df["question_type"] == "market"], question_fe_model=IMPUTED_MODEL_KEY
    )
    scores = pd.concat({"dataset": dataset, "market": market}, axis=1)
    scores["overall"] = 0.5 * scores["dataset"] + 0.5 * scores["market"]
    scores = scores[list(SCORE_TYPES)]
    # Rescale so Always 0.5 scores 0.25, then the Brier Index
    scores = scores + (0.25 - scores.loc[ALWAYS_05_MODEL_KEY])
    with np.errstate(invalid="ignore"):
        return (1 - np.sqrt(scores)) * 100


# =====================================================
# Resampling
# =====================================================


@dataclass
class Block:
    """The block's forecasts as arrays, ready for resampling."""

    rounds: List[str]
    models: np.ndarray  # model ids, in the order used for score arrays
    model_code: np.ndarray  # per row
    question_type: np.ndarray  # per row, "dataset" / "market"
    forecast: np.ndarray
    resolved_to: np.ndarray
    fe_eligible: np.ndarray
    fid: np.ndarray  # forecast unit (question x round x horizon) code per row
    cluster: np.ndarray  # base question code per row
    round_code: np.ndarray
    horizon: np.ndarray
    stratum: np.ndarray  # stratum code per row
    truth: pd.DataFrame  # full-data scores (models x SCORE_TYPES)
    model_info: pd.DataFrame
    n_strata: int = 0
    info: dict = field(default_factory=dict)
    # Fixed-difficulty scoring: adjusted Brier per row (Brier minus the full-data
    # question effect) and score cell per row (model x question type)
    two_way_fixed_effects: Optional[np.ndarray] = None
    cell: Optional[np.ndarray] = None


def _codes(values) -> np.ndarray:
    return pd.factorize(pd.Series(values), sort=True)[0].astype(np.int64)


def _score_frame(
    block: Block, rows: np.ndarray, question_pk: np.ndarray
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model_pk": block.models[block.model_code[rows]],
            "question_pk": question_pk.astype(str),
            "question_type": block.question_type[rows],
            "forecast": block.forecast[rows],
            "resolved_to": block.resolved_to[rows],
            "fe_eligible": block.fe_eligible[rows],
        }
    )


def _adjusted_brier(full: pd.DataFrame, fid: np.ndarray) -> np.ndarray:
    """Per row: Brier score minus the question effect estimated on the full block.

    Dataset: production's regression (brier ~ 1 | question + model, on the
    fe_eligible models), as in _mean_diff_adj_brier. Market: the Imputed
    Forecaster's Brier score on the same forecast unit.
    """
    brier = brier_score(full).values
    is_d = (full["question_type"] == "dataset").values
    question_fixed_effect = np.full(len(full), np.nan)

    in_fit = is_d & full["fe_eligible"].values
    d = full[in_fit].assign(brier_score=brier[in_fit])
    fe = pf.feols("brier_score ~ 1 | question_pk + model_pk", data=d).fixef()
    alpha = pd.Series(fe["C(question_pk)"])
    alpha.index = alpha.index.astype(int)
    question_fixed_effect[is_d] = alpha.reindex(fid[is_d]).values

    imputed = (~is_d) & (full["model_pk"] == IMPUTED_MODEL_KEY).values
    ref = pd.Series(brier[imputed], index=fid[imputed])
    question_fixed_effect[~is_d] = ref.reindex(fid[~is_d]).values

    if np.isnan(question_fixed_effect).any():
        raise ValueError("Some forecast units have no question effect")
    return brier - question_fixed_effect


def _cell_sums(block: Block, rows: np.ndarray, weights=None):
    """Sum of adjusted Brier and forecast count per score cell (model x type)."""
    n_cells = 2 * len(block.models)
    w = np.ones(len(rows)) if weights is None else weights
    cell = block.cell[rows]
    sums = np.bincount(
        cell, weights=block.two_way_fixed_effects[rows] * w, minlength=n_cells
    )
    counts = np.bincount(cell, weights=w, minlength=n_cells)
    return sums[None, :], counts[None, :]


def _fixed_scores(block: Block, sums: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Production's Brier Index from per-cell sums; shape (n, models, SCORE_TYPES).

    sums, counts: shape (n, 2 * models), cells ordered model-major (dataset, market).
    """
    n, n_models = sums.shape[0], len(block.models)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (sums / counts).reshape(n, n_models, 2)
    mean[counts.reshape(n, n_models, 2) == 0] = np.nan
    scores = np.empty((n, n_models, len(SCORE_TYPES)))
    scores[:, :, 0] = mean[:, :, 0]  # dataset
    scores[:, :, 1] = mean[:, :, 1]  # market
    scores[:, :, 2] = 0.5 * mean[:, :, 0] + 0.5 * mean[:, :, 1]  # overall
    # Rescale so Always 0.5 scores 0.25, then the Brier Index (as in score_models)
    a05 = int(np.searchsorted(block.models, ALWAYS_05_MODEL_KEY))
    scores = scores + (0.25 - scores[:, a05 : a05 + 1, :])
    with np.errstate(invalid="ignore"):
        return (1 - np.sqrt(scores)) * 100


def prepare_block(df: pd.DataFrame, rounds: List[str], config: StudyConfig) -> Block:
    """Arrays, strata and full-data scores for the block."""
    if config.balanced_block:
        n_present = df.groupby("model_pk")["forecast_due_date"].nunique()
        keep = n_present[n_present == len(rounds)].index
        df = df[df["model_pk"].isin(keep)].reset_index(drop=True)

    if config.strata == "type":
        stratum = df["question_type"].values
    elif config.strata == "source":
        stratum = df["source"].values
    else:
        stratum = np.zeros(len(df), dtype=int)

    models = np.array(sorted(df["model_pk"].unique()))
    model_code = np.searchsorted(models, df["model_pk"].values)
    block = Block(
        rounds=rounds,
        models=models,
        model_code=model_code,
        question_type=df["question_type"].values,
        forecast=df["forecast"].values.astype(float),
        resolved_to=df["resolved_to"].values.astype(float),
        fe_eligible=df["fe_eligible"].values.astype(bool),
        fid=_codes(df["question_pk"]),
        cluster=_codes(df["base_q"]),
        round_code=_codes(df["forecast_due_date"]),
        horizon=df["horizon"].values.astype(np.int64),
        stratum=_codes(stratum),
        truth=pd.DataFrame(),
        model_info=pd.DataFrame(),
    )
    block.n_strata = int(block.stratum.max()) + 1
    rows = np.arange(len(df))
    full = _score_frame(block, rows, block.fid)
    block.truth = score_models(full).reindex(models)
    block.two_way_fixed_effects = _adjusted_brier(full, block.fid)
    block.cell = block.model_code * 2 + (block.question_type == "market")
    # Fixed-difficulty scoring must reproduce production's score on the full block
    check = _fixed_scores(block, *_cell_sums(block, rows))[0]
    if not np.allclose(check, block.truth.values, equal_nan=True, atol=1e-9):
        raise RuntimeError("Fixed-difficulty scores differ from the full-data truth")

    info = df.groupby("model_pk").agg(
        model=("model", "first"),
        organization=("organization", "first"),
        external_submission=("external_submission", "first"),
        forecastbench_llm=("forecastbench_llm", "first"),
        forecastbench_comparison_model=("forecastbench_comparison_model", "first"),
        n_rounds_present=("forecast_due_date", "nunique"),
        full_data_n_questions=("base_q", "nunique"),
    )
    by_type = (
        df.groupby(["model_pk", "question_type"])["base_q"]
        .nunique()
        .unstack(fill_value=0)
    )
    for t in ("dataset", "market"):
        info[f"full_data_n_questions_{t}"] = by_type.get(t, 0)
    block.model_info = info.reindex(models)
    block.model_info.index.name = "model_pk"
    block.truth.index.name = "model_pk"
    block.info = {
        "rounds": rounds,
        "n_rows": len(df),
        "n_models": len(models),
        "n_questions": int(df["base_q"].nunique()),
        "n_forecast_units": int(df["question_pk"].nunique()),
    }
    return block


class Units:
    """Resampling units of one arm: which rows (and forecast units) each one holds."""

    def __init__(self, unit: np.ndarray, fid: np.ndarray, stratum: np.ndarray):
        unit = _codes(unit)
        order = np.lexsort((fid, unit))
        u, f = unit[order], fid[order]
        new_unit = np.r_[True, u[1:] != u[:-1]]
        starts = np.flatnonzero(new_unit)
        ends = np.r_[starts[1:], len(u)]
        new_f = new_unit | np.r_[True, f[1:] != f[:-1]]
        cum = np.cumsum(new_f) - 1
        local = cum - np.repeat(cum[starts], ends - starts)
        self.rows = [order[s:e] for s, e in zip(starts, ends)]
        self.local_fid = [local[s:e] for s, e in zip(starts, ends)]
        self.n_fid = cum[ends - 1] - cum[starts] + 1
        self.stratum = stratum[order[starts]]
        self.n_units = len(starts)

    def counts(self, by: str) -> np.ndarray:
        """Per-stratum count of forecast units ('forecasts') or units ('questions')."""
        n_strata = int(self.stratum.max()) + 1 if self.n_units else 0
        weights = self.n_fid if by == "forecasts" else np.ones(self.n_units)
        counts = np.bincount(self.stratum, weights=weights, minlength=n_strata)
        return counts.astype(int)

    def draw(self, rng, targets: np.ndarray, by: str) -> np.ndarray:
        """Units drawn with replacement, by stratum, until the targets are met."""
        drawn = []
        for s, target in enumerate(targets):
            pool = np.flatnonzero(self.stratum == s)
            if target <= 0 or len(pool) == 0:
                continue
            if by == "questions":
                drawn.append(pool[rng.integers(0, len(pool), size=target)])
            else:
                drawn.append(pool[_draw_until(rng, self.n_fid[pool], target)])
        return np.concatenate(drawn) if drawn else np.array([], dtype=int)

    def assemble(self, drawn: np.ndarray):
        """Rows of the drawn units, fresh forecast-unit ids, and draw index per row."""
        rows = np.concatenate([self.rows[u] for u in drawn])
        offsets = np.r_[0, np.cumsum(self.n_fid[drawn])[:-1]]
        fid = np.concatenate([self.local_fid[u] + o for u, o in zip(drawn, offsets)])
        draw = np.repeat(np.arange(len(drawn)), [len(self.rows[u]) for u in drawn])
        return rows, fid, draw


def _draw_until(rng, sizes: np.ndarray, target: int) -> np.ndarray:
    """Indices drawn with replacement until their sizes sum to target or more."""
    out, total = [], 0
    mean = sizes.mean()
    while total < target:
        k = max(16, int(np.ceil((target - total) / mean * 1.1)))
        idx = rng.integers(0, len(sizes), size=k)
        cs = total + np.cumsum(sizes[idx])
        hit = int(np.searchsorted(cs, target))
        if hit < k:
            out.append(idx[: hit + 1])
            break
        out.append(idx)
        total = cs[-1]
    return np.concatenate(out)


def _pair_key(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """One integer key per (a, b) pair; b may be -1 (market questions: no horizon)."""
    b = b.astype(np.int64) + 1
    return a.astype(np.int64) * (int(b.max()) + 1) + b


def _arm_units(arm: str, cluster, fid, round_code, horizon, stratum) -> Units:
    if arm == "question":
        unit = cluster
    elif arm == "question_round":
        unit = _pair_key(cluster, round_code)
    elif arm == "question_horizon":
        unit = _pair_key(cluster, horizon)
    else:  # production: question x round x horizon, drawn within each round
        unit = fid
        stratum = _pair_key(round_code, stratum)
    return Units(unit, fid, stratum)


# =====================================================
# One world: outer draw, inner bootstrap, intervals
# =====================================================

_BLOCK: Optional[Block] = None
_CONFIG: Optional[StudyConfig] = None


def _init_worker(block: Block, config: StudyConfig):
    global _BLOCK, _CONFIG
    _BLOCK, _CONFIG = block, config
    warnings.filterwarnings("ignore")


def _safe_score(block: Block, rows, question_pk) -> Tuple[pd.DataFrame, bool]:
    try:
        scores = score_models(_score_frame(block, rows, question_pk))
        return scores.reindex(block.models), True
    except Exception:
        empty = pd.DataFrame(np.nan, index=block.models, columns=list(SCORE_TYPES))
        return empty, False


_norm_cdf = np.vectorize(NormalDist().cdf, otypes=[float])
_norm_ppf = np.vectorize(NormalDist().inv_cdf, otypes=[float])


def _bca(est: np.ndarray, reps: np.ndarray, accel: np.ndarray):
    """BCa 95% interval per model (Efron 1987).

    Bias correction z0 from the share of replications below the estimate (ties
    count half; the share is kept within [0.5/B, 1 - 0.5/B]). Acceleration from the
    jackknife. Returns lower, upper, z0.
    """
    n_valid = np.isfinite(reps).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        below = (reps < est).sum(axis=0) + 0.5 * (reps == est).sum(axis=0)
        share = np.clip(below / n_valid, 0.5 / n_valid, 1 - 0.5 / n_valid)
    z0 = np.full(len(est), np.nan)
    ok = np.isfinite(share) & np.isfinite(accel)
    z0[ok] = _norm_ppf(share[ok])
    lower, upper = np.full(len(est), np.nan), np.full(len(est), np.nan)
    for i in np.flatnonzero(ok):
        alphas = []
        for z in (-Z_975, Z_975):
            denom = 1 - accel[i] * (z0[i] + z)
            alphas.append(
                _norm_cdf(z0[i] + (z0[i] + z) / denom) if denom > 0 else np.nan
            )
        if np.all(np.isfinite(alphas)):
            col = reps[:, i]
            lower[i], upper[i] = np.nanquantile(col[np.isfinite(col)], alphas)
    return lower, upper, z0


def _jackknife_accel(block: Block, rows: np.ndarray, units: "Units") -> np.ndarray:
    """BCa acceleration per model and score type, shape (models, SCORE_TYPES).

    Leave-one-unit-out jackknife over the arm's resampling units in the world
    (strata pooled), with question effects fixed at their full-data values in
    both difficulty modes (re-fitting changes scores by under ~1%, and a re-fit
    jackknife would need one regression per unit).
    """
    unit_sums, unit_counts = _unit_cell_sums(block, rows, units)
    loo = _fixed_scores(
        block,
        unit_sums.sum(axis=0) - unit_sums,
        unit_counts.sum(axis=0) - unit_counts,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = np.nanmean(loo, axis=0) - loo
        num = np.nansum(d**3, axis=0)
        den = 6 * np.nansum(d**2, axis=0) ** 1.5
    return np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)


def _studentized(est, reps, se_hat, se_reps):
    """Bootstrap-t 95% interval per model: est - t*(97.5%) x se, est - t*(2.5%) x se.

    t* = (replicate - est) / replicate SE. A model whose world SE is 0 (Always 0.5,
    the rescale anchor) gets the zero-width interval at its estimate.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = (reps - est) / se_reps
        t[~np.isfinite(t)] = np.nan
        t_lo, t_hi = np.nanquantile(t, [0.025, 0.975], axis=0)
    lower, upper = est - t_hi * se_hat, est - t_lo * se_hat
    zero = se_hat == 0
    lower[zero], upper[zero] = est[zero], est[zero]
    return lower, upper


def _intervals(
    est: np.ndarray,
    reps: np.ndarray,
    min_valid: int,
    accel: np.ndarray,
    se_hat: Optional[np.ndarray] = None,
    se_reps: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Wald, percentile, pivotal, BCa and studentized 95% intervals per model
    (columns of reps). Studentized needs se_hat and se_reps; NaN otherwise."""
    n_valid = np.isfinite(reps).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q_lo, q_hi = np.nanquantile(reps, [0.025, 0.975], axis=0)
        sd = np.nanstd(reps, axis=0, ddof=1)
    ok = (n_valid >= min_valid) & np.isfinite(est)
    out = {
        "n_valid_reps": n_valid,
        "wald": (est - Z_975 * sd, est + Z_975 * sd),
        "percentile": (q_lo, q_hi),
        "pivotal": (2 * est - q_hi, 2 * est - q_lo),
    }
    bca_lo, bca_hi, out["bca_z0"] = _bca(est, reps, accel)
    out["bca"] = (bca_lo, bca_hi)
    out["bca_accel"] = accel
    if se_hat is not None and se_reps is not None:
        out["studentized"] = _studentized(est, reps, se_hat, se_reps)
    else:
        out["studentized"] = (np.full(len(est), np.nan), np.full(len(est), np.nan))
    out["se_hat"] = se_hat if se_hat is not None else np.full(len(est), np.nan)
    for m in INTERVAL_METHODS:
        lo, hi = out[m]
        out[m] = (np.where(ok, lo, np.nan), np.where(ok, hi, np.nan))
    return out


def _replicate_refit(block, rows, units, targets, rng, config, want_se=False):
    """B replications, re-fitting production's scoring (incl. regression) each time.

    Returns scores, per-replication SEs (fixed-difficulty delta method; None unless
    want_se) and the number of failed replications.
    """
    reps = np.full((config.n_boot, len(block.models), len(SCORE_TYPES)), np.nan)
    se = np.full_like(reps, np.nan) if want_se else None
    if want_se:
        unit_sums, unit_counts = _unit_cell_sums(block, rows, units)
    n_failed = 0
    for b in range(config.n_boot):
        drawn = units.draw(rng, targets, config.target)
        r_rows, r_fid, _ = units.assemble(drawn)
        s, ok = _safe_score(block, rows[r_rows], r_fid)
        reps[b] = s.values
        n_failed += not ok
        if want_se:
            c = np.bincount(drawn, minlength=units.n_units).astype(float)
            se[b] = _delta_se(block, unit_sums, unit_counts, units.stratum, c)
    return reps, se, n_failed


def _unit_cell_sums(block: Block, rows: np.ndarray, units: "Units"):
    """Per arm unit: sum of adjusted Brier and forecast count per score cell."""
    n_cells = 2 * len(block.models)
    unit_of_row = np.empty(sum(len(r) for r in units.rows), dtype=np.int64)
    for u, r in enumerate(units.rows):
        unit_of_row[r] = u
    key = unit_of_row * n_cells + block.cell[rows]
    size = units.n_units * n_cells
    unit_sums = np.bincount(
        key, weights=block.two_way_fixed_effects[rows], minlength=size
    )
    unit_counts = np.bincount(key, minlength=size).astype(float)
    return (
        unit_sums.reshape(units.n_units, n_cells),
        unit_counts.reshape(units.n_units, n_cells),
    )


def _replicate_fixed(
    block, rows, units, targets, rng, config, want_se=False, chunk=250
):
    """B replications with fixed question effects.

    Each replication is a count vector over the arm's units; scores follow from
    (counts @ per-unit cell sums). Draws use the RNG exactly as _replicate_refit.
    Returns scores, per-replication SEs (None unless want_se) and 0 failures.
    """
    unit_sums, unit_counts = _unit_cell_sums(block, rows, units)
    reps = np.empty((config.n_boot, len(block.models), len(SCORE_TYPES)))
    se = np.full_like(reps, np.nan) if want_se else None
    for start in range(0, config.n_boot, chunk):
        n = min(chunk, config.n_boot - start)
        draws = np.zeros((n, units.n_units))
        for i in range(n):
            drawn = units.draw(rng, targets, config.target)
            draws[i] = np.bincount(drawn, minlength=units.n_units)
            if want_se:
                se[start + i] = _delta_se(
                    block, unit_sums, unit_counts, units.stratum, draws[i]
                )
        reps[start : start + n] = _fixed_scores(
            block, draws @ unit_sums, draws @ unit_counts
        )
    return reps, se, 0


def _delta_se(block, unit_sums, unit_counts, unit_stratum, c) -> np.ndarray:
    """Delta-method SE of each score (Brier Index scale), shape (models, SCORE_TYPES).

    The sample is the arm's units with multiplicities c (all ones for the world
    itself). Each score is a function of per-cell means (sum / count over units);
    a unit's influence on the rescaled Brier is its residual from the cell means,
    and the variance is the sum over strata of the c-weighted, stratum-centred
    squared influences (units treated as independent draws within strata). Question
    effects are held at their full-data values.
    """
    n_models = len(block.models)
    a05 = int(np.searchsorted(block.models, ALWAYS_05_MODEL_KEY))
    keep = c > 0
    cc, S, N = c[keep], unit_sums[keep], unit_counts[keep]
    tot_s, tot_n = cc @ S, cc @ N
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = tot_s / tot_n
        resid = np.where(tot_n > 0, (S - N * mean) / tot_n, 0.0)
    resid = resid.reshape(len(cc), n_models, 2)
    mean = mean.reshape(n_models, 2)
    # Rescaled Brier: model mean minus Always 0.5's mean, plus 0.25
    inf_d = resid[:, :, 0] - resid[:, a05 : a05 + 1, 0]
    inf_m = resid[:, :, 1] - resid[:, a05 : a05 + 1, 1]
    x_d = mean[:, 0] - mean[a05, 0] + 0.25
    x_m = mean[:, 1] - mean[a05, 1] + 0.25
    strata = np.unique(unit_stratum[keep], return_inverse=True)[1]
    onehot = np.eye(strata.max() + 1)[strata]  # units x strata
    n_s = onehot.T @ cc
    out = np.empty((n_models, len(SCORE_TYPES)))
    for j, (inf, x) in enumerate(
        [(inf_d, x_d), (inf_m, x_m), (0.5 * inf_d + 0.5 * inf_m, 0.5 * x_d + 0.5 * x_m)]
    ):
        first = onehot.T @ (cc[:, None] * inf)
        second = onehot.T @ (cc[:, None] * inf**2)
        var = (second - first**2 / n_s[:, None]).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            # Brier Index = 100 * (1 - sqrt(x)): d/dx = -50 / sqrt(x)
            out[:, j] = 50 / np.sqrt(x) * np.sqrt(np.maximum(var, 0))
    return out


def run_world(w: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Make world w, run each arm's inner bootstrap, return intervals + tracking."""
    block, config = _BLOCK, _CONFIG
    rng = np.random.default_rng([config.seed, w])
    by = config.target

    # Outer draw: whole questions until the block's targets are met
    outer = Units(block.cluster, block.fid, block.stratum)
    drawn = outer.draw(rng, outer.counts(by), by)
    rows, fid, draw = outer.assemble(drawn)
    w_cluster, w_fid = draw, fid
    w_round, w_horizon = block.round_code[rows], block.horizon[rows]
    w_stratum = block.stratum[rows]

    if config.refit_difficulty:
        est = _safe_score(block, rows, w_fid)[0].values
    else:
        est = _fixed_scores(block, *_cell_sums(block, rows))[0]
    tracking = _world_tracking(block, rows, block.cluster[rows], w_cluster)
    tracking.insert(0, "world", w)

    records = []
    for arm in config.arms:
        units = _arm_units(arm, w_cluster, w_fid, w_round, w_horizon, w_stratum)
        targets = units.counts(by)
        want_se = "studentized" in config.methods
        replicate = _replicate_refit if config.refit_difficulty else _replicate_fixed
        reps, se_reps, n_failed = replicate(
            block, rows, units, targets, rng, config, want_se=want_se
        )
        accel, se_hat = None, None
        if "bca" in config.methods:
            accel = _jackknife_accel(block, rows, units)
        if want_se:
            unit_sums, unit_counts = _unit_cell_sums(block, rows, units)
            se_hat = _delta_se(
                block, unit_sums, unit_counts, units.stratum, np.ones(units.n_units)
            )
        for j, st in enumerate(SCORE_TYPES):
            if st not in config.score_types:
                continue
            e = est[:, j]
            a = accel[:, j] if accel is not None else np.full(len(e), np.nan)
            iv = _intervals(
                e,
                reps[:, :, j],
                config.min_valid_reps,
                a,
                se_hat[:, j] if want_se else None,
                se_reps[:, :, j] if want_se else None,
            )
            for m in config.methods:
                rec = {
                    "world": w,
                    "model_pk": block.models,
                    "score_type": st,
                    "arm": arm,
                    "method": m,
                    "estimate": e,
                    "lower": iv[m][0],
                    "upper": iv[m][1],
                    "n_valid_reps": iv["n_valid_reps"],
                    "n_failed_reps": n_failed,
                }
                if m == "bca":
                    rec["bca_z0"] = iv["bca_z0"]
                    rec["bca_accel"] = iv["bca_accel"]
                if m == "studentized":
                    rec["se_hat"] = iv["se_hat"]
                records.append(pd.DataFrame(rec))
    return pd.concat(records, ignore_index=True), tracking


def _world_tracking(block: Block, rows, base_q, draw) -> pd.DataFrame:
    """Per model: questions in the world, as distinct questions and as draws."""
    d = pd.DataFrame(
        {
            "model_pk": block.models[block.model_code[rows]],
            "question_type": block.question_type[rows],
            "base_q": base_q,
            "draw": draw,
        }
    )
    out = pd.DataFrame(index=pd.Index(block.models, name="model_pk"))
    out["n_questions_distinct"] = d.groupby("model_pk")["base_q"].nunique()
    out["n_questions_draws"] = d.groupby("model_pk")["draw"].nunique()
    for t in ("dataset", "market"):
        dt = d[d["question_type"] == t]
        out[f"n_questions_distinct_{t}"] = dt.groupby("model_pk")["base_q"].nunique()
        out[f"n_questions_draws_{t}"] = dt.groupby("model_pk")["draw"].nunique()
    return out.fillna(0).astype(int).reset_index()


# =====================================================
# Summary tables
# =====================================================


def summarize(
    block: Block, records: pd.DataFrame, tracking: pd.DataFrame, n_worlds: int
):
    """Per model x score type x arm x interval method: coverage and tracking."""
    truth = block.truth.stack().rename("truth").reset_index()
    truth.columns = ["model_pk", "score_type", "truth"]
    r = records.merge(truth, on=["model_pk", "score_type"], how="left")
    has_iv = np.isfinite(r["lower"]) & np.isfinite(r["upper"]) & np.isfinite(r["truth"])
    r["has_interval"] = has_iv
    r["covered"] = has_iv & (r["lower"] <= r["truth"]) & (r["truth"] <= r["upper"])
    r["truth_below"] = has_iv & (r["truth"] < r["lower"])
    r["truth_above"] = has_iv & (r["truth"] > r["upper"])
    r["width"] = np.where(has_iv, r["upper"] - r["lower"], np.nan)
    r["has_estimate"] = np.isfinite(r["estimate"])
    r["valid_reps_if_estimate"] = np.where(r["has_estimate"], r["n_valid_reps"], np.nan)

    keys = ["model_pk", "score_type", "arm", "method"]
    g = r.groupby(keys)
    s = pd.DataFrame(
        {
            "truth": g["truth"].first(),
            "n_worlds_with_interval": g["has_interval"].sum(),
            "coverage": g["covered"].sum() / g["has_interval"].sum(),
            "miss_rate_truth_below": g["truth_below"].sum() / g["has_interval"].sum(),
            "miss_rate_truth_above": g["truth_above"].sum() / g["has_interval"].sum(),
            "mean_width": g["width"].mean(),
            "mean_world_estimate": g["estimate"].mean(),
            "median_valid_reps": g["valid_reps_if_estimate"].median(),
            "n_failed_reps": g["n_failed_reps"].sum(),
        }
    ).reset_index()

    t = tracking.copy()
    t["included"] = t["n_questions_draws"] > 0
    t["no_dataset"] = t["n_questions_draws_dataset"] == 0
    t["no_market"] = t["n_questions_draws_market"] == 0
    count_cols = [c for c in t.columns if c.startswith("n_questions_")]
    tg = t.groupby("model_pk")
    per_model = pd.DataFrame(
        {
            "n_worlds": n_worlds,
            "n_worlds_no_dataset": tg["no_dataset"].sum(),
            "n_worlds_no_market": tg["no_market"].sum(),
            "n_worlds_no_dataset_or_market": (t["no_dataset"] | t["no_market"])
            .groupby(t["model_pk"])
            .sum(),
        }
    )
    medians = t[t["included"]].groupby("model_pk")[count_cols].median()
    medians.columns = [f"median_{c}" for c in medians.columns]
    per_model = per_model.join(medians).join(block.model_info).reset_index()

    lead = list(block.model_info.columns)
    summary = per_model.merge(s, on="model_pk", how="right")
    first = ["model_pk"] + lead
    summary = summary[first + [c for c in summary.columns if c not in first]]
    return summary.sort_values(keys).reset_index(drop=True)


def coverage_wide(summary: pd.DataFrame) -> pd.DataFrame:
    """Coverage with one column per arm x interval method."""
    wide = summary.pivot_table(
        index=["model_pk", "score_type"],
        columns=["arm", "method"],
        values="coverage",
        dropna=False,
    )
    wide.columns = [f"coverage_{a}_{m}" for a, m in wide.columns]
    lead = summary.groupby(["model_pk", "score_type"])[["model", "truth"]].first()
    return lead.join(wide).reset_index()


# =====================================================
# Driver
# =====================================================


def run_coverage_study(
    config: StudyConfig, df_block: Optional[pd.DataFrame] = None
) -> dict:
    """Run the full study for one configuration.

    df_block: forecasts already loaded with `load_block` for this config's rounds
    (to reuse across scenarios). Loaded here when not given.
    Returns a dict with the summary table, wide coverage table, per-world intervals,
    per-world tracking and block information.
    """
    config.validate()
    rounds = select_block(config)
    if df_block is None:
        df_block = load_block(config.data_dir, rounds)
    block = prepare_block(df_block, rounds, config)

    worlds = range(config.n_worlds)
    if config.n_jobs > 1:
        with ProcessPoolExecutor(
            max_workers=config.n_jobs,
            initializer=_init_worker,
            initargs=(block, config),
        ) as ex:
            results = list(tqdm(ex.map(run_world, worlds), total=config.n_worlds))
    else:
        _init_worker(block, config)
        results = [run_world(w) for w in tqdm(worlds)]

    records = pd.concat([r[0] for r in results], ignore_index=True)
    tracking = pd.concat([r[1] for r in results], ignore_index=True)
    summary = summarize(block, records, tracking, config.n_worlds)
    return {
        "summary": summary,
        "coverage_wide": coverage_wide(summary),
        "world_intervals": records,
        "world_tracking": tracking,
        "block_info": {**block.info, "config": asdict(config)},
    }
