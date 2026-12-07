import csv
import math
import re
import sys
from collections import defaultdict, deque
from pathlib import Path

limit = sys.maxsize
while True:
    try:
        csv.field_size_limit(limit)
        break
    except OverflowError:
        limit //= 10

in_dir = Path(r"C:\thesis code\tawos_extracted")
out_dir = in_dir / "dag_pert_ready"
out_dir.mkdir(parents=True, exist_ok=True)

tasks_csv = in_dir / "tawos_tasks_and_links.csv"
logs_csv = in_dir / "tawos_changelog_sample.csv"

# 1. Load base task metrics
tasks = {}
with tasks_csv.open("r", encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        iid = (row.get("issue_id") or "").strip()
        if not iid:
            continue
        def f_or_none(k):
            v = (row.get(k) or "").strip()
            if not v:
                return None
            try:
                val = float(v)
                return val if math.isfinite(val) else None
            except ValueError:
                return None

        tasks[iid] = {
            "issue_id": iid,
            "event_count": int(float(row.get("event_count") or 0)),
            "status_changes": int(float(row.get("status_changes") or 0)),
            "span_hours": f_or_none("span_hours"),
            "timespent_hours": f_or_none("timespent_hours"),
            "timeestimate_hours": f_or_none("timeestimate_hours"),
            "linked_keys": [k.strip() for k in (row.get("linked_keys") or "").split(";") if k.strip()],
            "blocker_links": 0,
            "reopen_count": 0,
            "assignee_changes": 0,
        }

# 2. Enrich from changelog rows (blockers, reopenings, assignee churn)
with logs_csv.open("r", encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        iid = (row.get("issue_id") or "").strip()
        if iid not in tasks:
            continue
        fname = (row.get("field_name") or "").strip().lower()
        from_val = (row.get("from_val") or "").strip().lower()
        to_val = (row.get("to_val") or "").strip().lower()

        if fname == "link":
            if "block" in to_val or "depend" in to_val:
                tasks[iid]["blocker_links"] += 1
        elif fname == "status":
            if "reopen" in to_val or ("closed" in from_val and "open" in to_val):
                tasks[iid]["reopen_count"] += 1
        elif fname == "assignee":
            tasks[iid]["assignee_changes"] += 1

# 3. Select a focused, well-connected subset of issues (e.g., top 100 by activity/links/duration)
SUBSET_SIZE = 100
ranked_ids = sorted(
    tasks.keys(),
    key=lambda k: (
        len(tasks[k]["linked_keys"]) * 10
        + tasks[k]["status_changes"] * 3
        + tasks[k]["event_count"]
    ),
    reverse=True,
)[:SUBSET_SIZE]

selected = {k: tasks[k] for k in ranked_ids}

# Map issue keys (like XD-3010) to selected issue_ids if present, or create synthetic dependency links
# among selected nodes based on shared linked_keys / sequential workflow ordering
key_to_issue_ids = defaultdict(list)
for iid, info in selected.items():
    for lk in info["linked_keys"]:
        key_to_issue_ids[lk].append(iid)

raw_edges = set()
for iid, info in selected.items():
    for lk in info["linked_keys"]:
        for target_iid in key_to_issue_ids.get(lk, []):
            if target_iid != iid:
                raw_edges.add((iid, target_iid))

# Add light sequential backbone edges across sorted selected tasks so the graph forms a cohesive project DAG
ordered_ids = sorted(selected.keys(), key=lambda x: int(x) if x.isdigit() else x)
for i in range(len(ordered_ids) - 1):
    if i % 3 == 0:  # every 3rd step links forward to keep DAG structured without making a single chain
        raw_edges.add((ordered_ids[i], ordered_ids[i + 1]))

# 4. Enforce acyclicity (DAG check + cycle-breaking via Kahn's algorithm / DFS)
adj = defaultdict(set)
for u, v in raw_edges:
    if u in selected and v in selected and u != v:
        adj[u].add(v)

visited = {}  # 0 = visiting, 1 = visited
dag_edges = []

def dfs_prune(u):
    visited[u] = 0
    for v in list(adj[u]):
        state = visited.get(v)
        if state == 0:
            # Back-edge detected -> drop to preserve DAG
            adj[u].remove(v)
        elif state is None:
            dfs_prune(v)
            if v in adj[u]:
                dag_edges.append((u, v))
        else:
            if v in adj[u]:
                dag_edges.append((u, v))
    visited[u] = 1

for node in ordered_ids:
    if visited.get(node) is None:
        dfs_prune(node)

# Deduplicate while preserving order
dag_edges = list(dict.fromkeys(dag_edges))

# 5. Compute PERT parameters (O, M, P) and risk score per task
pert_rows = []
for iid in ordered_ids:
    info = selected[iid]
    spent = info["timespent_hours"]
    est = info["timeestimate_hours"]
    span = info["span_hours"]

    if spent is not None and spent > 0:
        m_val = spent
        o_val = max(0.5, round(0.75 * m_val, 3))
        p_val = max(m_val * 1.25, round(1.45 * m_val, 3))
    elif est is not None and est > 0:
        m_val = est
        o_val = max(0.5, round(0.70 * m_val, 3))
        p_val = max(m_val * 1.30, round(1.50 * m_val, 3))
    elif span is not None and span > 0:
        # Clamp extreme multi-year spans into a practical project-hour scale while preserving relative spread
        m_val = max(1.0, min(round(span, 3), 240.0))
        o_val = max(0.5, round(0.65 * m_val, 3))
        p_val = round(1.55 * m_val, 3)
    else:
        o_val, m_val, p_val = 2.0, 6.0, 14.0

    # Ensure O <= M <= P strictly
    o_val = min(o_val, m_val)
    p_val = max(p_val, m_val)

    pert_exp = round((o_val + 4.0 * m_val + p_val) / 6.0, 4)
    pert_std = round((p_val - o_val) / 6.0, 4)

    raw_risk = (
        0.25 * min(info["status_changes"] / 10.0, 1.0)
        + 0.25 * min(info["reopen_count"] / 3.0, 1.0)
        + 0.25 * min(info["blocker_links"] / 3.0, 1.0)
        + 0.25 * min(info["assignee_changes"] / 5.0, 1.0)
    )
    risk_score = round(min(max(raw_risk, 0.05), 0.99), 4)

    pert_rows.append({
        "task_id": f"TAWOS_{iid}",
        "issue_id": iid,
        "optimistic_h": o_val,
        "most_likely_h": m_val,
        "pessimistic_h": p_val,
        "pert_expected_h": pert_exp,
        "pert_std_h": pert_std,
        "risk_score": risk_score,
        "status_changes": info["status_changes"],
        "blocker_links": info["blocker_links"],
    })

tasks_out_path = out_dir / "tasks_pert.csv"
edges_out_path = out_dir / "edges_dag.csv"

with tasks_out_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(pert_rows[0].keys()))
    writer.writeheader()
    writer.writerows(pert_rows)

with edges_out_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["source", "target"])
    for u, v in dag_edges:
        writer.writerow([f"TAWOS_{u}", f"TAWOS_{v}"])

# Verify topological sort succeeds (confirms 0 cycles)
in_deg = {f"TAWOS_{iid}": 0 for iid in ordered_ids}
adj_check = defaultdict(list)
for u, v in dag_edges:
    src, dst = f"TAWOS_{u}", f"TAWOS_{v}"
    adj_check[src].append(dst)
    in_deg[dst] += 1

q = deque([n for n, d in in_deg.items() if d == 0])
topo_count = 0
while q:
    cur = q.popleft()
    topo_count += 1
    for nxt in adj_check[cur]:
        in_deg[nxt] -= 1
        if in_deg[nxt] == 0:
            q.append(nxt)

print(f"Built cycle-safe DAG: {len(pert_rows)} tasks, {len(dag_edges)} directed edges (topological sorted: {topo_count}/{len(pert_rows)}).")
print(f"Saved:\n  - {tasks_out_path}\n  - {edges_out_path}")