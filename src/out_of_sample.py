"""Out-of-sample test of ForecastBench's bootstrap standard errors (Phase 2).

For t earlier rounds and the test period that follows them (round t+1, or the next t
rounds):

1. Score every model on rounds 1..t (A) and on the test period (B), using one
   difficulty fit on all of these rounds. Dataset forecasts are kept only at horizons
   that have resolved in the test period.
2. Resample all of these rounds: question x round x horizon units, drawn within each
   round and source as in production ("production"), or whole questions, drawn within
   each source ("question").
3. Re-estimate difficulty on the resampled data and recompute A* - B*. Repeat n_boot
   times.
4. z = (A - B) / SD(A* - B*). If the standard errors are right and skill is stable, z
   has mean 0, SD 1, and |z| > 1.96 about 5% of the time.

The variances of A* and B* and their covariance are also calculated directly, with
question difficulty held fixed, to show what the standard error is made of.

Scores are difficulty-adjusted Brier scores (lower is better), so a positive z means
the model did better in the test period. Loading, filters and resampling units come
from cluster_bootstrap.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from cluster_bootstrap import (
    ALWAYS_05_MODEL_KEY,
    IMPUTED_MODEL_KEY,
    StudyConfig,
    _arm_units,
    _pair_key,
    eligible_rounds,
    load_block,
    prepare_block,
)
from ranking_sim import brier_score

METHODS = ("production", "question")
# Reference models: their scores are fixed by the difficulty adjustment
EXCLUDED_MODELS = (ALWAYS_05_MODEL_KEY, IMPUTED_MODEL_KEY)
# Largest accepted gap (Brier Index points) to production's scoring code
CHECK_TOLERANCE = 0.02


@dataclass
class OutOfSampleConfig:
    """Options for one run of the out-of-sample test."""

    data_dir: str
    t_start: str = "2025-03-02"  # first round
    every_start: bool = False  # repeat the test from every later first round
    equal_periods: bool = False  # test on the next t rounds instead of one round
    t_min: int = 2  # fewest earlier rounds
    n_boot: int = 500
    by_source: bool = True  # also report each question source
    # A model's by-source result needs at least this many questions from the source in
    # the test period, and in the earlier rounds
    min_source_questions: int = 10
    as_of: Optional[str] = None  # date for production's round rules (default: today)
    seed: int = 20251207
    n_jobs: int = 1


class Split:
    """Rounds 1..t and the test period, as forecast unit x model arrays."""

    def __init__(self, df: pd.DataFrame, rounds: List[str], t: int, config):
        test = df["forecast_due_date"].isin(rounds[t:])
        dataset = df["question_type"] == "dataset"
        resolved_horizons = df.loc[test & dataset, "horizon"].unique()
        keep = ~dataset | df["horizon"].isin(resolved_horizons)
        df, test = df[keep].reset_index(drop=True), test[keep].values

        self.block = prepare_block(
            df,
            rounds,
            StudyConfig(config.data_dir, rounds[0], len(rounds), 1, config.n_boot),
        )
        b = self.block
        n_units = b.fid.max() + 1

        # Per forecast unit: period, source, question type, question
        self.is_test = np.zeros(n_units, dtype=bool)
        self.is_test[b.fid] = test
        self.source = np.empty(n_units, dtype=np.int64)
        self.source[b.fid] = b.stratum
        self.is_dataset = np.zeros(n_units, dtype=bool)
        self.is_dataset[b.fid] = b.question_type == "dataset"
        self.sources = np.array(sorted(df["source"].unique()))
        self.source_is_dataset = np.zeros(len(self.sources), dtype=bool)
        self.source_is_dataset[self.source] = self.is_dataset

        # Models with forecasts in both periods
        codes = np.intersect1d(b.model_code[test], b.model_code[~test])
        self.models = b.models[codes]
        row = np.flatnonzero(np.isin(b.model_code, codes))
        col = np.searchsorted(codes, b.model_code[row])
        brier = brier_score(df).values
        self.brier = np.zeros((n_units, len(codes)))
        self.brier[b.fid[row], col] = brier[row]
        self.answered = np.zeros((n_units, len(codes)))
        self.answered[b.fid[row], col] = 1

        # Earlier rounds that each model took part in
        earlier = pd.DataFrame({"model": col, "round": b.round_code[row]})[~test[row]]
        self.n_rounds = earlier.groupby("model")["round"].nunique().values

        # Questions per period x source x model, for the by-source minimum
        n_questions = (
            pd.DataFrame(
                {
                    "test": test[row].astype(int),
                    "source": b.stratum[row],
                    "model": col,
                    "question": b.cluster[row],
                }
            )
            .groupby(["test", "source", "model"])["question"]
            .nunique()
        )
        self.n_questions = np.zeros((2, len(self.sources), len(codes)), dtype=int)
        self.n_questions[tuple(np.array(list(n_questions.index)).T)] = n_questions

        # Market difficulty: the Imputed Forecaster's Brier score
        self.effect = np.zeros(n_units)
        imputed = b.models[b.model_code] == IMPUTED_MODEL_KEY
        self.effect[b.fid[imputed]] = brier[imputed]

        # Dataset difficulty: rows of production's regression
        fit = np.flatnonzero((b.question_type == "dataset") & b.fe_eligible)
        self.dataset_units = np.flatnonzero(self.is_dataset)
        unit = np.searchsorted(self.dataset_units, b.fid[fit])
        fit_codes, fit_col = np.unique(b.model_code[fit], return_inverse=True)
        self.fit_answered = np.zeros((len(self.dataset_units), len(fit_codes)))
        self.fit_answered[unit, fit_col] = 1
        fit_brier = np.zeros_like(self.fit_answered)
        fit_brier[unit, fit_col] = brier[fit]
        self.fit_n = self.fit_answered.sum(axis=1)
        self.fit_unit_sum = fit_brier.sum(axis=1)
        self.fit_brier = fit_brier

        # One row per period x source, to sum over that group's units
        group = self.is_test * len(self.sources) + self.source
        self.groups = np.zeros((2 * len(self.sources), n_units))
        self.groups[group, np.arange(n_units)] = 1

    def difficulty(self, counts: np.ndarray) -> Optional[np.ndarray]:
        """Question effects when forecast unit u is drawn counts[u] times.

        Same least-squares fit as production's brier ~ 1 | question + model. All copies
        of a drawn unit have the same question effect, so the fit reduces to a linear
        system in the model effects, weighted by the counts. Returns None if the
        resample doesn't identify the effects.
        """
        w = counts[self.dataset_units]
        w_n = w / self.fit_n
        n_model = w @ self.fit_answered
        lhs = np.diag(n_model) - (self.fit_answered * w_n[:, None]).T @ (
            self.fit_answered
        )
        rhs = w @ self.fit_brier - (w_n * self.fit_unit_sum) @ self.fit_answered
        # Minimum-norm solution, as effects are identified only up to a level
        # (np.linalg.lstsq's SVD occasionally fails to converge here)
        values, vectors = np.linalg.eigh(lhs)
        nonzero = values > values[-1] * 1e-10
        if nonzero.sum() < (n_model > 0).sum() - 1:
            return None
        v = vectors[:, nonzero]
        model_effect = v @ ((v.T @ rhs) / values[nonzero])
        effect = self.effect.copy()
        effect[self.dataset_units] = (
            self.fit_unit_sum - self.fit_answered @ model_effect
        ) / self.fit_n
        return effect

    def group_sums(self, counts: np.ndarray):
        """Sum of adjusted Brier and number of forecasts, period x source x model."""
        shape = (2, len(self.sources), len(self.models))
        effect = self.difficulty(counts)
        if effect is None:
            return np.full(shape, np.nan), np.full(shape, np.nan)
        g = self.groups * counts
        n = g @ self.answered
        total = g @ self.brier - (g * effect) @ self.answered
        return total.reshape(shape), n.reshape(shape)

    def scores(self, counts: np.ndarray) -> np.ndarray:
        """Difficulty-adjusted Brier, period x (overall, dataset, market, sources) x
        model."""
        total, n = self.group_sums(counts)
        d = self.source_is_dataset
        with np.errstate(invalid="ignore", divide="ignore"):
            dataset = total[:, d].sum(axis=1) / n[:, d].sum(axis=1)
            market = total[:, ~d].sum(axis=1) / n[:, ~d].sum(axis=1)
            by_source = total / n
        overall = 0.5 * dataset + 0.5 * market
        return np.concatenate(
            [np.stack([overall, dataset, market], axis=1), by_source], axis=1
        )

    def variance_parts(
        self, unit_of_fid: np.ndarray, stratum_of_unit: np.ndarray
    ) -> np.ndarray:
        """Var(A*), Var(B*) and Cov(A*, B*) when whole units are drawn within strata.

        Calculated directly by the delta method, with question difficulty held fixed.
        Returns (Var A*, Var B*, Cov) x (overall, dataset, market) x model.
        """
        n_units, n_models = len(stratum_of_unit), len(self.models)
        adjusted = self.brier - self.difficulty(np.ones(len(self.effect)))[:, None]
        stratum_size = np.bincount(stratum_of_unit)[:, None]
        parts = []
        for in_type in (self.is_dataset, ~self.is_dataset):
            # Effect of one more draw of a unit on each model's A and B
            influence = np.zeros((2, n_units, n_models))
            for period, in_period in enumerate((~self.is_test, self.is_test)):
                weight = self.answered * (in_type & in_period)[:, None]
                with np.errstate(invalid="ignore"):
                    weight = weight / weight.sum(axis=0)
                deviation = weight * (adjusted - (weight * adjusted).sum(axis=0))
                np.add.at(influence[period], unit_of_fid, deviation)
                stratum_sum = np.zeros((len(stratum_size), n_models))
                np.add.at(stratum_sum, stratum_of_unit, influence[period])
                stratum_mean = stratum_sum / np.maximum(stratum_size, 1)
                influence[period] -= stratum_mean[stratum_of_unit]
            a, b = influence
            parts.append([(x * y).sum(axis=0) for x, y in ((a, a), (b, b), (a, b))])
        dataset, market = np.array(parts)
        return np.stack([0.25 * dataset + 0.25 * market, dataset, market], axis=1)

    def check_against_production(self):
        """The direct difficulty fit must reproduce production's full-data scores."""
        total, n = self.group_sums(np.ones(len(self.effect)))
        total, n = total.sum(axis=0), n.sum(axis=0)
        d = self.source_is_dataset
        a05 = int(np.flatnonzero(self.models == ALWAYS_05_MODEL_KEY)[0])
        truth = self.block.truth.loc[self.models]
        for score_type, mask in (("dataset", d), ("market", ~d)):
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = total[mask].sum(axis=0) / n[mask].sum(axis=0)
                index = (1 - np.sqrt(mean - mean[a05] + 0.25)) * 100
            gap = np.abs(index - truth[score_type].values)
            if (
                np.nanmax(gap) > CHECK_TOLERANCE
                or (np.isnan(index) != truth[score_type].isna().values).any()
            ):
                raise RuntimeError(
                    f"{score_type} scores differ from production's by up to "
                    f"{np.nanmax(gap):.3f} Brier Index points"
                )


def _reported_scores(split: Split, config: OutOfSampleConfig):
    """(name, column in Split.scores, models to report) per reported score."""
    include = ~np.isin(split.models, EXCLUDED_MODELS)
    out = [
        (name, j, include) for j, name in enumerate(("overall", "dataset", "market"))
    ]
    if config.by_source:
        enough = (split.n_questions >= config.min_source_questions).all(axis=0)
        for s, name in enumerate(split.sources):
            out.append((name, 3 + s, include & enough[s]))
    return out


def run_split(df: pd.DataFrame, rounds: List[str], t: int, config) -> pd.DataFrame:
    """z values for one t: one row per method, score and model.

    df: forecasts of `rounds` (rounds 1..t, then the test period), from load_block.
    """
    split = Split(df, rounds, t, config)
    split.check_against_production()
    b = split.block
    actual = split.scores(np.ones(len(split.effect)))
    diff = actual[0] - actual[1]

    records = []
    for method in METHODS:
        rng = np.random.default_rng([config.seed, t, METHODS.index(method)])
        # Production draws within each round and source. A whole question can be in
        # several rounds, so it is drawn within its source.
        stratum = b.stratum
        if method == "production":
            stratum = _pair_key(b.round_code, b.stratum)
        units = _arm_units(method, b.cluster, b.fid, b.round_code, b.horizon, stratum)
        unit_of_fid = np.empty(len(split.effect), dtype=np.int64)
        for u, unit_rows in enumerate(units.rows):
            unit_of_fid[b.fid[unit_rows]] = u
        targets = units.counts("questions")  # as many units per stratum as in the data
        reps = np.empty((config.n_boot,) + diff.shape)
        for i in range(config.n_boot):
            drawn = units.draw(rng, targets, "questions")
            s = split.scores(np.bincount(drawn, minlength=units.n_units)[unit_of_fid])
            reps[i] = s[0] - s[1]
        valid = np.isfinite(reps)
        n_valid = valid.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(valid, reps, 0).sum(axis=0) / n_valid
            var = np.where(valid, (reps - mean) ** 2, 0).sum(axis=0) / (n_valid - 1)
            se = np.sqrt(var)
            z = np.where(se > 0, diff / se, np.nan)
        # Overall, dataset and market scores only: no table needs them by source
        parts = np.full((3,) + diff.shape, np.nan)
        parts[:, :3] = split.variance_parts(unit_of_fid, units.stratum)
        var_a, var_b, cov = parts

        for name, j, models in _reported_scores(split, config):
            m = np.flatnonzero(models & np.isfinite(z[j]))
            records.append(
                pd.DataFrame(
                    {
                        "first_round": rounds[0],
                        "t": t,
                        "first_test_round": rounds[t],
                        "method": method,
                        "score": name,
                        "model_pk": split.models[m],
                        "n_rounds_1_to_t": split.n_rounds[m],
                        "score_rounds_1_to_t": actual[0, j, m],
                        "score_test_period": actual[1, j, m],
                        "se_difference": se[j, m],
                        "z": z[j, m],
                        "n_valid_reps": n_valid[j, m],
                        "var_rounds_1_to_t": var_a[j, m],
                        "var_test_period": var_b[j, m],
                        "covariance": cov[j, m],
                    }
                )
            )
    return pd.concat(records, ignore_index=True)


# =====================================================
# Driver
# =====================================================

_DF: Optional[pd.DataFrame] = None


def _init_worker(df: pd.DataFrame):
    global _DF
    _DF = df


def _run_t(args) -> pd.DataFrame:
    rounds, t, config = args
    df = _DF[_DF["forecast_due_date"].isin(rounds)]
    return run_split(df, rounds, t, config)


def select_splits(config: OutOfSampleConfig) -> List[Tuple[List[str], int]]:
    """(rounds 1..t plus the test period, t) for every first round and t that fit."""
    rounds = eligible_rounds(config.data_dir, config.as_of)
    if config.t_start not in rounds:
        raise ValueError(f"{config.t_start} is not an eligible round: {rounds}")
    rounds = rounds[rounds.index(config.t_start) :]
    splits = []
    for first in range(len(rounds) if config.every_start else 1):
        for t in range(config.t_min, len(rounds)):
            end = first + t + (t if config.equal_periods else 1)
            if end <= len(rounds):
                splits.append((rounds[first:end], t))
    if not splits:
        raise ValueError(f"Too few rounds from {config.t_start}: {rounds}")
    return splits


def run_out_of_sample(config: OutOfSampleConfig) -> pd.DataFrame:
    """z values for every first round and t."""
    splits = select_splits(config)
    df = load_block(
        config.data_dir, sorted({r for rounds, _ in splits for r in rounds})
    )
    # Longest histories first, so that they don't run alone at the end
    jobs = [(r, t, config) for r, t in sorted(splits, key=lambda s: -len(s[0]))]
    if config.n_jobs > 1:
        with ProcessPoolExecutor(config.n_jobs, None, _init_worker, (df,)) as ex:
            results = list(tqdm(ex.map(_run_t, jobs), total=len(jobs)))
    else:
        _init_worker(df)
        results = [_run_t(job) for job in tqdm(jobs)]
    z = pd.concat(results, ignore_index=True)
    return z.sort_values(["first_round", "t"], kind="stable", ignore_index=True)
