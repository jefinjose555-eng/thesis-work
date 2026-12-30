# A Multi-Agent AI Architecture for Predictive Risk Detection and Task Dependency Optimization in Software Engineering

Code, benchmark inputs and result files of the master's thesis of Jefin Jose (Transport and Telecommunication Institute, Riga; adviser Assoc. Prof. N. Spiridovska).

The system parses a task graph, estimates the project finish time with PERT three-point estimates and Monte Carlo simulation (P85), scores task risk, crashes the selected task by 20 % and re-simulates until P85 is at or below the deadline (100 h) or the crash limit is reached. The loop is a LangGraph `StateGraph` with three nodes (parser, simulator, optimizer) and a conditional loop edge.

"Task dependency optimization" in the title means dependency-aware selection of the tasks to crash on a fixed dependency graph. The main experiments do not change the dependencies; `dep_relax.py` is a small exploratory test that removes dependencies to measure the potential.

All results of Sections 5.1 to 5.11 are simulated. The durations of the TAWOS graph in those sections are derived, not observed. Section 5.12 uses durations built from real logged times.

## Version 1.1 (December 2026): sampler correction

Version 1.0 called `random.triangular(low, high, mode)` with the arguments in the order (optimistic, most likely, pessimistic), so M acted as the upper limit and P as the mode. This was corrected in `adaptive_pipeline.py` and `monte_carlo_pipeline.py` (the call is now `random.triangular(O, P, M)`), and the clamping wrapper was removed from the TAWOS scripts. **All experiments of thesis Chapter 5 were rerun.** P85 values are higher than in version 1.0. See `CHANGELOG.md`.

## Repository map

| File | Role | Thesis section |
|---|---|---|
| `adaptive_pipeline.py` | LangGraph closed loop; `__main__` runs the 5-task prototype | 3.5, 5.1 |
| `run_prototype.py` | Prototype for seed 42 and for 30 seeds | 5.1, 5.3 |
| `synthetic_generator.py` | Random projects of 25, 50, 100 tasks | 4.7, 5.4 |
| `extract_tawos_subset.py`, `build_tawos_dag_pert.py` | Build the 100-task TAWOS graph, PERT inputs and rule-based risk score from the TAWOS SQL dump | 4.8 |
| `run_tawos_adaptive.py`, `run_tawos_sweep.py` | TAWOS runs, single seed: Longest-ML vs Risk-Guided at 2, 10, 25, 40 crashes | 5.3 |
| `closed_loop_crashing.py` | Deterministic critical-path crashing trace | Appendix 8 |
| `seeded_experiments.py` | Seeded runs on synthetic and TAWOS graphs. Policies `ml`, `risk`, `cp` (critical path), `cr` and `crx` (risk score restricted to critical-path tasks); learned scores via `RISK_FILE` | 5.3, 5.10 |
| `dep_relax.py` | Exploratory test: relax (remove) dependencies instead of crashing tasks, greedy and random selection, 10 seeds | 5.13 |
| `agg.py` | Combines the result files into the numbers of the thesis tables | 5.10 |
| `risk_models.py` | Ridge, XGBoost, simplified ANFIS on the TAWOS change-log table | 5.10.4 |
| `learned_risk.py` | XGBoost, simplified ANFIS, compact KAN-style net; writes `learned_risk.csv` | 5.10.5 |
| `empirical_demo.py` | Compares the thesis durations (cap 240 h) with durations built from real logged times, on the same 100-task graph | 5.12.2 |
| `empirical_experiments.py` | Real-data durations (triangular, bootstrap, conditional), policies random / risk-guided / critical-path / most-events / risk on critical path, 10 seeds, 95 % intervals; writes `empirical_results_v2.json` and `.csv` | 5.12.3 |
| `validation_experiments.py` | Risk score against real time spent (Spearman, bootstrap, permutation) and calibration of the P85 on pseudo-projects; writes `validation_results.json` | 5.12.4, 5.12.5 |
| `plan_forecast.py` (with `example_history.csv`, `example_plan.csv`) | End-user script: forecast a new project from the logged times of finished tasks | 5.12.7 |
| `tawos_extracted/` | Benchmark inputs: `tawos_tasks_and_links.csv`, `dag_pert_ready/` | 4.8, Appendices |
| `results/` | Result files of version 1.1 (see below) | 5.x |
| `learned_risk.csv`, `random_risk.csv` | Learned and random risk rankings used as inputs | 5.10.5 |

## Setup

Package versions are pinned in `requirements.txt`; `scikit-learn` and `xgboost` are needed only for `learned_risk.py` and `risk_models.py`.

```
git clone https://github.com/jefinjose555-eng/thesis-work
cd thesis-work
py -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

(PowerShell: `.venv\Scripts\activate`; Linux/macOS: `source .venv/bin/activate` and use `python` instead of `py`.)

Run every command from the repository root. The scripts read the data from the folder `tawos_extracted` next to them. Some older scripts have the path `C:\thesis code\tawos_extracted` at the top (`data_dir`); edit that line if you clone elsewhere. The seeded and empirical scripts use the environment variable `TAWOS_DIR` and default to `tawos_extracted`. Set it only if the data folder is somewhere else: `set TAWOS_DIR=<path>` (PowerShell: `$env:TAWOS_DIR="..."`; Linux/macOS: `export TAWOS_DIR=...`).

## Data

The files needed for all experiments in thesis Chapter 5 are in `tawos_extracted/`. The raw TAWOS SQL dump is not included because of its size; it is only needed to re-run `extract_tawos_subset.py` and `build_tawos_dag_pert.py`. TAWOS v1.1: https://github.com/SOLAR-group/TAWOS (Tawosi, Moussa and Sarro, MSR 2022).

## Reproducing the results (version 1.1)

All runs are seeded. Values may differ by a few tenths of an hour between Python versions.

| Step | Command | Expected result |
|---|---|---|
| Prototype | `py run_prototype.py` | Seed 42: P85 119.22 h, then 108.55 h (crash of task 2), then 103.09 h (crash of task 4); the 100 h target is not reached within two iterations. Over 30 seeds: 118.6 h before and 103.4 h after |
| Synthetic graphs | `py seeded_experiments.py synthetic 1 10 syn.json` | Mean first-pass P85 about 170 / 238 / 307 h for 25 / 50 / 100 tasks; two crashes gain only 1.4 to 3.5 h, less than the variation between graphs |
| TAWOS, ten seeds | `py seeded_experiments.py tawos 1 10 tawos.json` | Baseline about 3,234 h. After 40 crashes: Longest-ML about 3,177 h, Risk-Guided about 3,070 h, critical-path rule about 2,584 h; the combined rules `cr` and `crx` give the same as the critical-path rule |
| Learned scores in the loop | `set RISK_FILE=learned_risk.csv` and `set RISK_COL=risk_hybrid` (or `risk_xgb`, `risk_anfis`, `risk_kan`), `set POLICIES=risk`, then `py seeded_experiments.py tawos 1 10 lr_hybrid.json` | About 2,960 h at 40 crashes (hybrid, XGBoost, ANFIS), about 3,017 h (KAN-style) |
| Random-ranking control | same command with `RISK_COL=r0` ... `r29` from `random_risk.csv` | Mean about 2,940 h at 40 crashes (30 rankings) |
| Dependency relaxation (exploratory, about 1 min) | `py dep_relax.py 1 10 dep.json` | Baseline about 3,233 h; greedy relaxation of 2 soft dependencies about 1,914 h, of 5 about 1,385 h; random relaxation far weaker. An upper bound without a cost model (thesis Section 5.13) |
| Exploratory models | `py risk_models.py` | R2 on log(1 + time spent): ridge about 0.21, XGBoost about 0.26, simplified ANFIS about 0.19 |
| Learned scores | `py learned_risk.py` | Cross-validated R2: XGBoost about 0.25, ANFIS 0.17, KAN-style 0.16; writes `learned_risk.csv` |
| Durations from real data (about 5 s) | `py empirical_demo.py` | Median logged time 2.0 h; P85 of the same graph about 79 h (triangular from real percentiles), about 295 h (bootstrap), about 441 h (conditional) |
| Task selection on real durations (about 5 s) | `py empirical_experiments.py` | Triangular model, 40 crashes: none 78.5 h, random 72.5 h, Risk-Guided 74.7 h, critical-path 63.5 h, risk on critical path 63.5 h (10 seeds, 95 % intervals in `empirical_results_v2.json`) |
| Risk score and P85 calibration (about 10 s) | `py validation_experiments.py` | Spearman of the reduced risk score with real time about +0.20 (shuffled control +0.03); coverage of the bootstrap P85 about 85 %, of the triangular P85 about 64 to 74 % |
| End-user forecast (about 2 s) | `py plan_forecast.py example_history.csv example_plan.csv --deadline 250 --crashes 10` | P50/P85/P95, probability of meeting the deadline and the tasks to accelerate first |

The result files of the runs used in the thesis are in `results/` (`proto.json`, `syn.json`, `tawos_main.json`, `tawos_main_b.json`, `lr_risk_*.json`, `rr_*.json`, `empirical_results_v2.json`). `agg.py` reads them from a folder called `out/`, so copy the files there or edit the path at the top of the script.

Notes:

- XGBoost results can differ in the third decimal between library versions.
- `synthetic_generator.py` is not seeded; the seeded version is in `seeded_experiments.py`.
- The old single-seed scripts `run_tawos_sweep.py` and `run_tawos_adaptive.py` still run, but their numbers are one seed only. The thesis tables use the ten-seed runs.

## Main findings and limits

- With durations derived from 1,518 real logged times (thesis Section 5.12), a critical-path rule lowers the P85 by about 19 % after 40 crashes (triangular model). Selection by the risk score is not better than random selection, and restricting the risk score to critical-path tasks gives the same result as the critical-path rule alone.
- The risk score has a weak positive rank correlation with real time spent (about 0.20; number of events about 0.43). A P85 obtained by resampling real durations is calibrated (about 85 % coverage on pseudo-projects); a triangular three-point P85 is overconfident (64 to 74 %).
- On the prototype the closed loop lowered the simulated P85 from 119.22 h to 103.09 h and did not reach the 100 h target. On the TAWOS graph with invented durations, Risk-Guided beats the duration-only baseline (Longest-ML), but random task selection does better on average, so the risk scores are not shown to select better than chance. A critical-path rule reduces P85 by about 20 %.
- The multi-agent form is not shown to be better than the same rules applied in a single script. The contribution is the evaluation.
- The learned models (R2 0.16 to 0.25) are weak estimators of task effort. The KAN-style network is a compact NumPy implementation and not the published B-spline KAN.
- Limits: only 8.7 % of the issues have a logged time; the calibration uses pseudo-projects (random chains of real issues); the 20 % reduction per crash is an assumption; the system has not been used on a real project.
- Practical use and limits of the figures are discussed in thesis Section 5.11.
