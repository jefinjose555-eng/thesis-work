import csv
import random
from collections import defaultdict
from pathlib import Path

import adaptive_pipeline as ap
from adaptive_pipeline import build_adaptive_pipeline

data_dir = Path(r"C:\thesis code\tawos_extracted\dag_pert_ready")
tasks_path = data_dir / "tasks_pert.csv"
edges_path = data_dir / "edges_dag.csv"

deps_by_target = defaultdict(list)
with edges_path.open("r", encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        src = (row.get("source") or "").strip()
        dst = (row.get("target") or "").strip()
        if src and dst:
            deps_by_target[dst].append(src)

base_tasks = []
risk_lookup = {}
with tasks_path.open("r", encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        tid = (row.get("task_id") or "").strip()
        if not tid:
            continue
        opt = float(row["optimistic_h"])
        ml = float(row["most_likely_h"])
        pess = float(row["pessimistic_h"])
        opt = max(0.1, min(opt, ml))
        pess = max(ml, pess)
        risk = float(row.get("risk_score") or 0.0)
        risk_lookup[tid] = risk
        base_tasks.append({
            "id": tid,
            "name": f"{tid} (risk={risk:.2f})",
            "opt": opt,
            "ml": ml,
            "pess": pess,
            "risk": risk,
            "deps": deps_by_target.get(tid, []),
            "crashed": False,
        })

_orig_tri = random.triangular


def safe_triangular(low, high, mode=None):
    a, b = float(low), float(high)
    if a > b:
        a, b = b, a
    c = float(mode) if mode is not None else (a + b) / 2.0
    c = min(max(c, a), b)
    return _orig_tri(a, b, c)


random.triangular = safe_triangular


def run_experiment(max_iters: int, sim_runs: int, risk_guided: bool, seed: int = 42):
    random.seed(seed)
    fresh_tasks = [dict(t, deps=list(t["deps"])) for t in base_tasks]

    # Temporarily adjust iteration cap & optional risk-guided selection in optimizer
    orig_opt = ap.optimization_decision_agent

    def custom_optimizer(state):
        data = state["dag_metrics"]
        G = data["graph"]
        p85 = data["p85_duration"]
        iterations = state["iteration_count"]
        log = list(state.get("optimization_log", []))
        target_threshold = 100.0

        if p85 > target_threshold and iterations < max_iters:
            candidates = [n for n in data["topo_order"] if not G.nodes[n]["crashed"]]
            if candidates:
                if risk_guided:
                    chosen = max(
                        candidates,
                        key=lambda n: (risk_lookup.get(n, 0.0), G.nodes[n]["ml"])
                    )
                else:
                    chosen = max(candidates, key=lambda n: G.nodes[n]["ml"])
                G.nodes[chosen]["crashed"] = True
                log.append(f"Iter {iterations + 1}: Crashed {chosen} (risk={risk_lookup.get(chosen, 0.0):.2f}) -> P85={p85}")

            return {
                "iteration_count": iterations + 1,
                "dag_metrics": {"graph": G, "topo_order": data["topo_order"]},
                "optimization_log": log,
                "risk_report": "RE-OPTIMIZING",
            }

        report = f"Done after {iterations} iters; final P85={p85} hrs"
        log.append(report)
        return {"risk_report": report, "optimization_log": log}

    ap.optimization_decision_agent = custom_optimizer
    try:
        app = build_adaptive_pipeline()
        res = app.invoke({
            "raw_tasks": fresh_tasks,
            "simulation_runs": sim_runs,
            "iteration_count": 0,
            "dag_metrics": {},
            "risk_report": "",
            "optimization_log": [],
        })
        final_p85 = res.get("dag_metrics", {}).get("p85_duration")
        crashed_count = sum(1 for n in res["dag_metrics"]["graph"].nodes if res["dag_metrics"]["graph"].nodes[n]["crashed"])
        return final_p85, crashed_count
    finally:
        ap.optimization_decision_agent = orig_opt


print(f"{'Mode':<14} | {'MaxIters':<8} | {'SimRuns':<7} | {'Crashed':<7} | {'Final P85 (h)':<13}")
print("-" * 62)
for risk_mode in [False, True]:
    mode_label = "Risk-Guided" if risk_mode else "Longest-ML"
    for iters in [2, 10, 25, 40]:
        p85, n_crashed = run_experiment(max_iters=iters, sim_runs=2000, risk_guided=risk_mode, seed=42)
        print(f"{mode_label:<14} | {iters:<8} | {2000:<7} | {n_crashed:<7} | {p85:<13}")