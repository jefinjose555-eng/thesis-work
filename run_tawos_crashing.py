import csv
from collections import defaultdict, deque
from pathlib import Path

data_dir = Path(r"C:\thesis code\tawos_extracted\dag_pert_ready")
tasks_path = data_dir / "tasks_pert.csv"
edges_path = data_dir / "edges_dag.csv"

tasks = {}
with tasks_path.open("r", encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        tid = row["task_id"]
        o_h = float(row["optimistic_h"])
        m_h = float(row["most_likely_h"])
        p_h = float(row["pessimistic_h"])
        exp_h = float(row["pert_expected_h"])
        std_h = float(row["pert_std_h"])
        risk = float(row["risk_score"])
        tasks[tid] = {
            "task_id": tid,
            "O": o_h,
            "M": m_h,
            "P": p_h,
            "dur": exp_h,
            "std": std_h,
            "risk": risk,
        }

adj = defaultdict(list)
preds = defaultdict(list)
in_deg = {tid: 0 for tid in tasks}

with edges_path.open("r", encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        u, v = row["source"], row["target"]
        if u in tasks and v in tasks:
            adj[u].append(v)
            preds[v].append(u)
            in_deg[v] += 1


def critical_path(durations: dict[str, float]):
    q = deque([tid for tid, d in in_deg.items() if d == 0])
    topo = []
    deg_copy = dict(in_deg)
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

    slack = {tid: round(ls[tid] - es[tid], 4) for tid in topo}
    crit_nodes = [tid for tid in topo if abs(slack[tid]) < 1e-6]
    return project_end, crit_nodes, slack


base_dur = {tid: t["dur"] for tid, t in tasks.items()}
base_end, crit_nodes, slack = critical_path(base_dur)

# Crash critical tasks up to 25% of their duration (clamped at optimistic_h)
crashed_dur = dict(base_dur)
crashed_tasks = []
for tid in crit_nodes:
    min_allowed = tasks[tid]["O"]
    target_reduction = 0.25 * base_dur[tid]
    new_d = max(min_allowed, round(base_dur[tid] - target_reduction, 4))
    if new_d < base_dur[tid]:
        crashed_dur[tid] = new_d
        crashed_tasks.append((tid, round(base_dur[tid], 2), round(new_d, 2), tasks[tid]["risk"]))

crashed_end, new_crit_nodes, _ = critical_path(crashed_dur)

print(f"Baseline Critical Path Duration : {base_end:.2f} h ({len(crit_nodes)} critical tasks)")
print(f"After Crashing Critical Tasks   : {crashed_end:.2f} h (saved {base_end - crashed_end:.2f} h)")
print(f"Tasks Crashed                   : {len(crashed_tasks)}")
for tid, old_d, new_d, r in crashed_tasks[:10]:
    print(f"  {tid}: {old_d}h -> {new_d}h (risk={r})")