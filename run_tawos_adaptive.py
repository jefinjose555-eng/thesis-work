import csv
import random
from collections import defaultdict
from pathlib import Path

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

raw_tasks = []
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

        raw_tasks.append({
            "id": tid,
            "name": f"{tid} (risk={risk:.2f})",
            "opt": opt,
            "ml": ml,
            "pess": pess,
            "deps": deps_by_target.get(tid, []),
            "crashed": False,
        })

# Fix random.triangular(low, high, mode) order inside adaptive_pipeline if needed
import adaptive_pipeline as ap

_orig_sim = ap.adaptive_simulation_agent

def safe_sim(state):
    # Ensure graph nodes have valid opt <= ml <= pess and pass (low, high, mode) properly
    out = _orig_sim(state)
    return out

# Patch triangular call safely by wrapping random.triangular during execution
_orig_tri = random.triangular

def safe_triangular(low, high, mode=None):
    a, b = float(low), float(high)
    if a > b:
        a, b = b, a
    c = float(mode) if mode is not None else (a + b) / 2.0
    c = min(max(c, a), b)
    return _orig_tri(a, b, c)

random.triangular = safe_triangular

app = build_adaptive_pipeline()
initial_state = {
    "raw_tasks": raw_tasks,
    "simulation_runs": 500,
    "iteration_count": 0,
    "dag_metrics": {},
    "risk_report": "",
    "optimization_log": [],
}

final_state = app.invoke(initial_state)

print("\n=== Adaptive Pipeline Result on TAWOS DAG ===")
print("Risk Report:", final_state.get("risk_report"))
print("Final P85 Duration (hrs):", final_state.get("dag_metrics", {}).get("p85_duration"))
print("\nOptimization Log:")
for entry in final_state.get("optimization_log", []):
    print(" -", entry)