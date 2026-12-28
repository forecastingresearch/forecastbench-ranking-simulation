# Ranking Simulation

Three simulation environments for `ForecastBench`:

1. **Ranking simulation:** testing different ranking methods for `ForecastBench`.
2. **Cluster bootstrap coverage study:** testing the coverage of different bootstrapping methods for constructing confidence intervals for individual forecaster skill.
3. **Out-of-sample test:** testing the bootstrap standard errors against each model's score in the next round.

## Project Structure
```
ranking-simulation/
├── src/                        # Main source code
│   ├── ranking_sim.py          # Core simulation functions
│   ├── cluster_bootstrap.py    # Cluster bootstrap coverage study
│   ├── out_of_sample.py        # Out-of-sample test
│   └── model_release_dates.py  # LLM release dates for the coverage study
├── tests/                      # Unit tests
│   └── test_ranking_sim.py     # Test suite
├── notebooks/                  # Jupyter notebooks for development
│   └── dev.ipynb               # Development playground
├── data/                       # Data directory (contents not tracked)
│   ├── raw/                    # Input data
│   ├── processed/              # Processed data
│   └── results/                # Simulation outputs
├── run_simulation.py           # Main script to run simulations
├── run_cluster_bootstrap.py    # Main script to run the coverage study
└── run_out_of_sample.py        # Main script to run the out-of-sample test
```

## Setup

Clone the Github repo. Create the expected data directories and install the requirements:
```bash
mkdir -p data/{raw,processed,results}
pip install -r requirements.txt
```

Run tests:
```bash
make test
```

Run linter:
```bash
make lint
```

## Requirements

- GNU Make
- Python 3.7+
- See `requirements.txt` for required Python packages

---

## 1. Ranking simulation

### Overview

The simulation uses 2024 July forecasting round which had 111 forecasters (humans & LLMs) answering 471 questions. Each forecaster provided a forecast for each question, providing a very clean dataset that can be used to construct a simulation environment.

This project currently compares three ranking methods:
- **Brier Score**: Standard accuracy metric for probabilistic predictions
- **Brier Skill Score (BSS)**: Performance relative to a reference model
- **Peer Score**: Performance relative to the average of all models

The simulation tests how robust these rankings are across simulations.

### Data

Copy the July 2024 leaderboard data into `data/raw`:
```bash
cp tests/data/2024_07_21_llm_and_human_leaderboard.pkl data/raw/llm_and_human_leaderboard.pkl
```

### Usage

```bash
python run_simulation.py
```

---

## 2. Cluster bootstrap coverage study

### Overview

The simulation uses several consecutive rounds of real forecasts. It draws simulated worlds by whole question (all rounds and horizons) within each question source, then bootstraps each world with four resampling units: question, question × round, question × horizon, and production's question × round × horizon. It reports how often each unit's 95% intervals (Wald, percentile, pivotal, BCa, studentized) contain each model's full-data overall, dataset and market scores.

### Data

Put ForecastBench's processed forecast sets (one folder per forecast due date) in `data/raw/forecastbench-processed-forecast-sets`. Release dates of ForecastBench's LLMs are in `src/model_release_dates.py`; add any new models there.

### Usage

```bash
python run_cluster_bootstrap.py
```

## 3. Out-of-sample test

### Overview

For each number of earlier rounds t, the test compares a model's score on rounds 1 to t with its score on the next round. It divides the difference by its bootstrap standard error, re-estimating question difficulty in every replication, to get a z value. It does this for production's resampling and for whole questions. If the standard errors are right, the z values have a standard deviation near 1. It uses the same data as the coverage study.

### Usage

```bash
python run_out_of_sample.py                        # all seven tables
python run_out_of_sample.py --tables 1 2           # only these tables
python run_out_of_sample.py --tables 2 --use-saved # from the saved z values of an earlier run
```

Tables 1-5 come from the main run. Table 6 (training and test periods of equal length) and Table 7 (every possible first round) each need their own, longer run. By default, only rounds that were eligible on 2026-12-27 are used; change this with `--as-of`.
