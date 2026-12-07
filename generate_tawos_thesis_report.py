from thesis_reporter import generate_thesis_report

tawos_report_data = {
    "dataset": "TAWOS v1.1 (100-task, 57-edge acyclic subgraph)",
    "pipeline": "adaptive_pipeline.py (LangGraph StateGraph)",
    "simulation_runs_per_pass": 2000,
    "random_seed": 42,
    "sweep_results": [
        {"mode": "Longest-ML",  "max_iters": 2,  "crashed_tasks": 2,  "final_p85_hours": 2617.78},
        {"mode": "Longest-ML",  "max_iters": 10, "crashed_tasks": 10, "final_p85_hours": 2570.43},
        {"mode": "Longest-ML",  "max_iters": 25, "crashed_tasks": 25, "final_p85_hours": 2572.97},
        {"mode": "Longest-ML",  "max_iters": 40, "crashed_tasks": 40, "final_p85_hours": 2568.42},
        {"mode": "Risk-Guided", "max_iters": 2,  "crashed_tasks": 2,  "final_p85_hours": 2573.89},
        {"mode": "Risk-Guided", "max_iters": 10, "crashed_tasks": 10, "final_p85_hours": 2569.55},
        {"mode": "Risk-Guided", "max_iters": 25, "crashed_tasks": 25, "final_p85_hours": 2529.94},
        {"mode": "Risk-Guided", "max_iters": 40, "crashed_tasks": 40, "final_p85_hours": 2481.86},
    ],
    "key_findings": {
        "best_p85_hours": 2481.86,
        "best_mode": "Risk-Guided at 40 iterations",
        "longest_ml_40_iter_p85_hours": 2568.42,
        "p85_reduction_vs_longest_ml_at_40_iters_hours": 86.56,
        "p85_reduction_vs_longest_ml_at_2_iters_hours": 43.89,
    },
    "artifacts": {
        "sweep_csv": r"C:\thesis code\tawos_extracted\dag_pert_ready\tawos_adaptive_sweep.csv",
        "comparison_chart": r"C:\thesis code\thesis_figures\tawos_risk_vs_longest_ml.png",
    },
}

generate_thesis_report(tawos_report_data, filename="tawos_thesis_execution_report.json")