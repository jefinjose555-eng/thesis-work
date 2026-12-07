import json
import os
import matplotlib.pyplot as plt

def generate_thesis_plots():
    """Reads the evaluation results and generates performance visualization charts for the thesis."""
    print("--- [Thesis Visualizer] Generating Evaluation Charts ---")
    
    input_path = os.path.join(os.getcwd(), "thesis_scale_evaluation_results.json")
    if not os.path.exists(input_path):
        print(f"Error: Could not find {input_path}. Run synthetic_generator.py first.")
        return
        
    with open(input_path, "r") as f:
        data = json.load(f)
        
    task_counts = [item["task_count"] for item in data]
    optimization_steps = [item["total_optimization_steps"] for item in data]
    
    # Create output directory for figures if needed
    os.makedirs("thesis_figures", exist_ok=True)
    
    # Plot 1: Optimization Iterations vs. Scale Size
    plt.figure(figsize=(8, 5))
    plt.plot(task_counts, optimization_steps, marker='o', color='b', linestyle='-', linewidth=2, markersize=8)
    plt.title("Multi-Agent Optimization Iterations Across Project Scale", fontsize=12, fontweight='bold')
    plt.xlabel("Total Project Task Count ($N$)", fontsize=10)
    plt.ylabel("Required Optimization Steps", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.xticks(task_counts)
    plt.yticks([0, 1, 2, 3])
    
    chart_path = os.path.join("thesis_figures", "optimization_scaling_performance.png")
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Visualization chart successfully saved to: {chart_path}")

if __name__ == "__main__":
    generate_thesis_plots()