import random
import json
import os
from adaptive_pipeline import build_adaptive_pipeline

def generate_synthetic_project(num_tasks: int = 50, max_deps: int = 3) -> list:
    """Generates a structurally valid synthetic DAG project dataset with PERT estimates."""
    tasks = []
    
    task_names_pool = [
        "System Architecture", "Database Schema", "API Gateway", "Auth Module",
        "Data Pipeline", "Model Training", "Evaluation Harness", "Dashboard UI",
        "Logging Service", "Cache Layer", "Security Audit", "Load Testing",
        "CI/CD Pipeline", "Containerization", "Documentation", "Deployment Setup"
    ]
    
    for i in range(1, num_tasks + 1):
        if i == 1:
            deps = []
        else:
            num_d = random.randint(0, min(max_deps, i - 1))
            deps = sorted(random.sample(range(1, i), num_d))
            
        opt = random.randint(5, 15)
        ml = opt + random.randint(5, 20)
        pess = ml + random.randint(10, 30)
        
        name_base = task_names_pool[(i - 1) % len(task_names_pool)]
        task_name = f"{name_base} (Node {i})"
        
        tasks.append({
            "id": i,
            "name": task_name,
            "opt": opt,
            "ml": ml,
            "pess": pess,
            "deps": deps
        })
        
    return tasks

def run_thesis_scale_evaluation():
    """Runs the multi-agent adaptive pipeline across multiple dataset scales for thesis evaluation."""
    print("--- [Thesis Evaluator] Starting Large-Scale Benchmark Suite ---")
    
    scales = [25, 50, 100]
    evaluation_results = []
    
    app = build_adaptive_pipeline()
    
    for size in scales:
        print(f"\nEvaluating Scale: {size} Tasks...")
        synthetic_tasks = generate_synthetic_project(num_tasks=size)
        
        initial_state = {
            "raw_tasks": synthetic_tasks,
            "simulation_runs": 200,
            "iteration_count": 0,
            "dag_metrics": {},
            "risk_report": "",
            "optimization_log": []
        }
        
        result = app.invoke(initial_state)
        
        eval_summary = {
            "task_count": size,
            "final_risk_report": result["risk_report"],
            "total_optimization_steps": result["iteration_count"],
            "logs": result["optimization_log"]
        }
        evaluation_results.append(eval_summary)
        
    output_path = os.path.join(os.getcwd(), "thesis_scale_evaluation_results.json")
    with open(output_path, "w") as f:
        json.dump(evaluation_results, f, indent=4)
        
    print(f"\nBenchmark complete! Results exported to: {output_path}")

if __name__ == "__main__":
    run_thesis_scale_evaluation()