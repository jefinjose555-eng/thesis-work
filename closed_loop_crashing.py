import csv
from collections import defaultdict, deque
from pathlib import Path

data_dir = Path(r"C:\thesis code\tawos_extracted\dag_pert_ready")
tasks_path = data_dir / "tasks_pert.csv"
edges_path = data_dir / "edges_dag.csv"
out_trace_path = data_dir / "closed_loop_trace.csv"

CRASH_STEP_FRACTION = 0.10  # 10% reduction per step on chosen critical task
MAX_STEPS = 25

tasks = {}
with tasks_path.open("r", encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        tid = row["task_id"]
        tasks[tid] = {
            "task_id": tid,
            "O": float(row["optimistic_h"]),
            "M": float(row["most_likely_h"]),
            "P": float(row["pessimistic_h"]),
            "dur": float(row["pert_expected_h"]),
            "std": float(row["pert_std_h"]),
            "risk": float(row["risk_score"]),
        }

adj = defaultdict(list)
in_deg = {tid: 0 for tid in tasks}
with edges_path.open("r", encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        u, v = row["source"], row["target"]
        if u in tasks and v in tasks:
            adj[u].append(v)
            in_deg[v] += 1


def critical_path(durations: dict[str, float]):
    deg_copy = dict(in_deg)
    q = deque([tid for tid, d in deg_copy.items() if d == 0])
    topo = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in adj[u]:
            deg_copy[v] -= 1
            if deg_copy[v] == 0:
                q.append(v)

    es = {tid: 0.0 for tid in topo}
    ef = {}
    for u in topo:
        ef[u] = es[u] + durations[u]
        for v in adj[u]:
            if ef[u] > es[v]:
                es[v] = ef[u]

    project_end = max(ef.values()) if ef else 0.0
    lf = {tid: project_end for tid in topo}
    ls = {}
    for u in reversed(topo):
        if adj[u]:
            lf[u] = min(ls[v] for v in adj[u])
        ls[u] = lf[u] - durations[u]

    slack = {tid: ls[tid] - es[tid] for tid in topo}
    crit_nodes = [tid for tid in topo if abs(slack[tid]) < 1e-6]
    return project_end, crit_nodes


current_dur = {tid: t["dur"] for tid, t in tasks.items()}
initial_end, _ = critical_path(current_dur)

trace_rows = []
for step in range(1, MAX_STEPS + 1):
    cur_end, crit_nodes = critical_path(current_dur)

    # Filter critical tasks that can still be crashed above optimistic_h
    candidates = [
        tid for tid in crit_nodes
        if current_dur[tid] > tasks[tid]["O"] + 1e-6
    ]
    if not candidates:
        print(f"Step {step}: No crashable critical tasks remaining.")
        break

    # Closed-loop selection: highest risk_score first, then longest current duration
    chosen = max(candidates, key=lambda tid: (tasks[tid]["risk"], current_dur[tid]))
    old_d = current_dur[chosen]
    new_d = max(tasks[chosen]["O"], round(old_d * (1.0 - CRASH_STEP_FRACTION), 4))
    current_dur[chosen] = new_d

    next_end, next_crit = critical_path(current_dur)
    step_saved = round(cur_end - next_end, 4)
    cum_saved = round(initial_end - next_end, 4)

    trace_rows.append({
        "step": step,
        "chosen_task": chosen,
        "risk_score": tasks[chosen]["risk"],
        "old_dur_h": round(old_d, 4),
        "new_dur_h": round(new_d, 4),
        "cp_before_h": round(cur_end, 4),
        "cp_after_h": round(next_end, 4),
        "step_saved_h": step_saved,
        "cumulative_saved_h": cum_saved,
        "critical_count_after": len(next_crit),
    })

with out_trace_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(trace_rows[0].keys()) if trace_rows else ["step"])
    writer.writeheader()
    writer.writerows(trace_rows)

final_end, final_crit = critical_path(current_dur)
print(f"Initial CP Duration : {initial_end:.2f} h")
print(f"Final CP Duration   : {final_end:.2f} h (Total saved: {initial_end - final_end:.2f} h over {len(trace_rows)} steps)")
print(f"Final Critical Count: {len(final_crit)} tasks")
print(f"Trace saved to      : {out_trace_path}")
for r in trace_rows[:8]:
    print(f"  Step {r['step']:2d} | {r['chosen_task']} (risk={r['risk_score']}) | {r['old_dur_h']}h -> {r['new_dur_h']}h | CP: {r['cp_after_h']}h (saved {r['step_saved_h']}h)")