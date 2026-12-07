import csv
import os
from pathlib import Path
import matplotlib.pyplot as plt

out_dir = Path(r"C:\thesis code\tawos_extracted\dag_pert_ready")
out_dir.mkdir(parents=True, exist_ok=True)
csv_path = out_dir / "tawos_adaptive_sweep.csv"

fig_dir = Path(r"C:\thesis code\thesis_figures")
fig_dir.mkdir(parents=True, exist_ok=True)
chart_path = fig_dir / "tawos_risk_vs_longest_ml.png"

rows = [
    {"mode": "Longest-ML",  "max_iters": 2,  "sim_runs": 2000, "crashed": 2,  "final_p85_h": 2617.78},
    {"mode": "Longest-ML",  "max_iters": 10, "sim_runs": 2000, "crashed": 10, "final_p85_h": 2570.43},
    {"mode": "Longest-ML",  "max_iters": 25, "sim_runs": 2000, "crashed": 25, "final_p85_h": 2572.97},
    {"mode": "Longest-ML",  "max_iters": 40, "sim_runs": 2000, "crashed": 40, "final_p85_h": 2568.42},
    {"mode": "Risk-Guided", "max_iters": 2,  "sim_runs": 2000, "crashed": 2,  "final_p85_h": 2573.89},
    {"mode": "Risk-Guided", "max_iters": 10, "sim_runs": 2000, "crashed": 10, "final_p85_h": 2569.55},
    {"mode": "Risk-Guided", "max_iters": 25, "sim_runs": 2000, "crashed": 25, "final_p85_h": 2529.94},
    {"mode": "Risk-Guided", "max_iters": 40, "sim_runs": 2000, "crashed": 40, "final_p85_h": 2481.86},
]

with csv_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["mode", "max_iters", "sim_runs", "crashed", "final_p85_h"])
    writer.writeheader()
    writer.writerows(rows)

iters = [2, 10, 25, 40]
longest_ml_p85 = [2617.78, 2570.43, 2572.97, 2568.42]
risk_guided_p85 = [2573.89, 2569.55, 2529.94, 2481.86]

plt.figure(figsize=(8, 5))
plt.plot(iters, longest_ml_p85, marker="s", linestyle="--", linewidth=2, markersize=7, label="Longest-ML Crashing")
plt.plot(iters, risk_guided_p85, marker="o", linestyle="-", linewidth=2, markersize=7, label="Risk-Guided Crashing")
plt.title("TAWOS 100-Task DAG: Final P85 Duration vs. Crash Iterations", fontsize=12, fontweight="bold")
plt.xlabel("Maximum Optimization Iterations / Crashed Tasks", fontsize=10)
plt.ylabel("Final P85 Duration (hours)", fontsize=10)
plt.xticks(iters)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.savefig(chart_path, dpi=300, bbox_inches="tight")
plt.close()

print("Saved CSV  :", csv_path)
print("Saved Chart:", chart_path)