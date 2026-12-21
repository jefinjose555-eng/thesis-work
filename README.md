# A Multi-Agent AI Architecture for Predictive Risk Detection and Task Dependency Optimization in Software Engineering

Code, benchmark inputs and result files of the master's thesis of Jefin Jose (Transport and Telecommunication Institute, Riga; adviser Assoc. Prof. N. Spiridovska).

The system parses a task graph, estimates the project finish time with PERT three-point estimates and Monte Carlo simulation (P85), scores task risk, crashes the selected task by 20 % and re-simulates until P85 is at or below the deadline (100 h) or the crash limit is reached. The loop is a LangGraph `StateGraph` with three nodes (parser, simulator, optimizer) and a conditional loop edge.

All results are simulated. The durations of the TAWOS graph are derived, not observed.

## Repository map

| File | Role | Thesis section |
|---|---|---|
| `adaptive_pipeline.py` | LangGraph closed loop; `__main__` runs the 5-task prototype | 3.5, 5.1 |
| `synthetic_generator.py` | Random projects of 25, 50, 100 tasks | 4.7, 5.4 |
| `extract_tawos_subset.py`, `build_tawos_dag_pert.py` | Build the 100-task TAWOS graph, PERT inputs and rule-based risk score from the TAWOS SQL dump | 4.8 |
| `run_tawos_adaptive.py`, `run_tawos_sweep.py` | TAWOS runs: Longest-ML vs Risk-Guided at 2, 10, 25, 40 crashes | 5.3 |
| `closed_loop_crashing.py` | Deterministic critical-path crashing trace | Appendix 8 |
| `seeded_experiments.py` | 10-seed runs, synthetic graphs, timing, learned risk tables (`RISK_FILE`), critical-path control (`POLICIES=cp`) | 5.10 |
| `risk_models.py` | Ridge, XGBoost, simplified ANFIS on the TAWOS change-log table | 5.10.4 |
| `learned_risk.py` | XGBoost, simplified ANFIS, compact KAN-style net; writes `learned_risk.csv` | 5.10.5 |
| `empirical_demo.py` | Compares the thesis durations (cap 240 h) with durations built from real logged times, on the same 100-task graph | 5.12.2 |
| `empirical_experiments.py` | Real-data durations (triangular, bootstrap, conditional), policies random / risk-guided / critical-path / most-events, 10 seeds, 95 % intervals; writes `empirical_results.json` and `.csv` | 5.12.3 |
| `validation_experiments.py` | Risk score against real time spent (Spearman, bootstrap, permutation) and calibration of the P85 on pseudo-projects; writes `validation_results.json` | 5.12.4, 5.12.5 |
| `plan_forecast.py` (with `example_history.csv`, `example_plan.csv`) | End-user script: forecast a new project from the logged times of finished tasks; prints P50/P85/P95, the probability of meeting a deadline and the tasks to accelerate first | 5.12.7 |
| `tawos_extracted/` | Benchmark inputs: `tawos_tasks_and_links.csv`, `dag_pert_ready/` (`tasks_pert.csv`, `edges_dag.csv`, `closed_loop_trace.csv`, `tawos_adaptive_sweep.csv`) | 4.8, Appendices 2, 9-11 |
| `*.json`, `learned_risk.csv`, `random_risk.csv` | Result files | 5.x |

## Setup

Tested with Python 3.15.2 on Windows, in a fresh clone with a virtual environment (2026-12-19). Package versions are pinned in `requirements.txt`; `scikit-learn` and `xgboost` are needed only for `learned_risk.py` and `risk_models.py`.

```
git clone https://github.com/jefinjose555-eng/thesis-work
cd thesis-work
py -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

(PowerShell: `.venv\Scripts\activate`; Linux/macOS: `source .venv/bin/activate` and use `python` instead of `py`.)

Run every command from the repository root. The scripts read the data from the folder `tawos_extracted` next to them. The older scripts have the path `C:\thesis code\tawos_extracted` at the top (`data_dir`); edit that line if you clone elsewhere. The supplementary scripts (`seeded_experiments.py`, `risk_models.py`, `learned_risk.py`) use the environment variable `TAWOS_DIR` and default to `tawos_extracted`, so they need no change:

Optional: `set TAWOS_DIR=<path to tawos_extracted>` (PowerShell: `$env:TAWOS_DIR="..."`; Linux/macOS: `export TAWOS_DIR=...`) if the data folder is somewhere else.

## Data

The files needed for all experiments in thesis Sections 5.1 to 5.10 are in `tawos_extracted/`. The raw TAWOS SQL dump is not included because of its size; it is only needed to re-run `extract_tawos_subset.py` and `build_tawos_dag_pert.py`. TAWOS v1.1: https://github.com/SOLAR-group/TAWOS (Tawosi, Moussa and Sarro, MSR 2022).

## Reproducing the results

| Step | Command | Expected result |
|---|---|---|
| Prototype | `py adaptive_pipeline.py` | Not seeded, so it varies by a few tenths: about 110 h before and about 96 h after crashing tasks 2 and 4 (one repetition: 109.83 and 95.64 h). The archived run in `thesis_execution_report.json` gave 110.03 and 95.90 h (-12.84 %) |
| TAWOS sweep (seed 42) | `py run_tawos_sweep.py` | Longest-ML 2617.78 / 2570.43 / 2572.97 / 2568.42 h; Risk-Guided 2573.89 / 2569.55 / 2529.94 / 2481.86 h (2 / 10 / 25 / 40 crashes) |
| Ten seeds | `py seeded_experiments.py tawos thesis 1 10 tawos_thesis.json` | Risk-Guided below Longest-ML in 10 of 10 seeds at 2, 25, 40 crashes (the seeds change the simulation noise only; task selection is deterministic) |
| Synthetic graphs | `py seeded_experiments.py synthetic thesis 1 10 syn_thesis.json` | Mean first-pass P85 about 152 / 213 / 278 h for 25 / 50 / 100 tasks |
| Exploratory models | `py risk_models.py` | R2 on log(1 + time spent): ridge about 0.21, XGBoost about 0.26, simplified ANFIS about 0.19 |
| Learned scores | `py learned_risk.py` | Cross-validated R2: XGBoost about 0.25, ANFIS 0.17, KAN-style 0.16; writes `learned_risk.csv` |
| Learned scores in the loop | `set RISK_FILE=learned_risk.csv` and `set RISK_COL=risk_hybrid` (or `risk_xgb`, `risk_anfis`, `risk_kan`), then `py seeded_experiments.py tawos thesis 1 10 lr_hybrid.json` | Mean final P85 at 40 crashes about 2397 h (hybrid), 2441 h (KAN-style) |
| Critical-path control | `set POLICIES=cp` (clear `RISK_FILE`), then `py seeded_experiments.py tawos thesis 1 10 cp.json` | About 2092 h at 40 crashes (about 20 % below the baseline) |
| Durations from real data (about 5 s) | `py empirical_demo.py` | Median logged time 2.0 h; P85 of the same graph about 3,240 h (thesis values), about 79 h (triangular from real percentiles), about 291 h (bootstrap) |
| Task selection on real durations (about 5 s) | `py empirical_experiments.py` | Triangular model, 40 crashes: none 78.5 h, random 72.5 h, Risk-Guided 74.7 h, critical-path 63.5 h (10 seeds, 95 % intervals in `empirical_results.json`) |
| Risk score and P85 calibration (about 10 s) | `py validation_experiments.py` | Spearman of the reduced risk score with real time about +0.20 (shuffled control +0.03); coverage of the bootstrap P85 about 85 %, of the triangular P85 about 64 to 74 % |
| End-user forecast (about 2 s) | `py plan_forecast.py example_history.csv example_plan.csv --deadline 250 --crashes 10` | P85 about 295 h; probability of finishing within 250 h about 80 %; ten tasks to accelerate are listed |
| Random-ranking control | run the learned-score command with `RISK_COL=r0` ... `r29` from `random_risk.csv` | Mean about 2379 h at 40 crashes |

Notes:

- XGBoost results can differ in the third decimal between library versions (R2 0.248 against 0.246 on two machines).
- `synthetic_generator.py` is not seeded, so its numbers differ between runs; the seeded version is in `seeded_experiments.py`.
- The sampling call in `adaptive_pipeline.py` passes (O, M, P) to `random.triangular(low, high, mode)`, so M acts as the upper limit and P as the mode. This lowers absolute hours; the corrected variant (`corrected` instead of `thesis`) gives the same ranking of policies. See thesis Sections 2.4 and 6.3.

## Main findings and limits

- With durations derived from 1,518 real logged times (thesis Section 5.12), a critical-path rule lowers the P85 by about 19 % after 40 crashes (triangular model); selection by the risk score is not better than random selection.
- The risk score has a weak positive rank correlation with real time spent (about 0.20; number of events about 0.43). A P85 obtained by resampling real durations is calibrated (about 85 % coverage on pseudo-projects); a triangular three-point P85 is overconfident (64 to 74 %).
- Limits: only 8.7 % of the issues have a logged time; the calibration uses pseudo-projects (random chains of real issues); the 20 % reduction per crash is an assumption; the system has not been used on a real project.

- The closed loop reduces the simulated P85: 110.03 h to 95.90 h on the prototype.
- On the TAWOS graph, Risk-Guided beats the duration-only baseline (Longest-ML), but random task selection does about as well, so the risk scores are not shown to select better than chance. A critical-path rule reduces P85 by about 20 %.
- The learned models (R2 0.16 to 0.25) are weak estimators of task effort. The KAN-style network is a compact NumPy implementation and not the published B-spline KAN.
- Practical use and limits of the figures are discussed in thesis Section 5.11.