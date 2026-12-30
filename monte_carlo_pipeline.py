import networkx as nx
import random
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Any

class MonteCarloState(TypedDict):
    raw_tasks: List[Dict[str, Any]]
    simulation_runs: int
    monte_carlo_results: Dict[str, Any]
    risk_report: str

def probabilistic_parser_agent(state: MonteCarloState):
    """Parses tasks with optimistic, most likely, and pessimistic hour estimates."""
    print("--- [Agent 1] Probabilistic DAG Parser Running ---")
    tasks = state["raw_tasks"]
    
    G = nx.DiGraph()
    for task in tasks:
        G.add_node(
            task["id"], 
            name=task["name"], 
            opt=task["opt"], 
            ml=task["ml"], 
            pess=task["pess"]
        )
        for dep in task["deps"]:
            G.add_edge(dep, task["id"])
            
    if not nx.is_directed_acyclic_graph(G):
        raise ValueError("Cycle detected in task dependencies!")
        
    return {"monte_carlo_results": {"graph": G, "topo_order": list(nx.topological_sort(G))}}

def monte_carlo_simulation_agent(state: MonteCarloState):
    """Runs Monte Carlo simulation sampling PERT/Beta-like task durations."""
    print("--- [Agent 2] Monte Carlo Simulation Agent Running ---")
    data = state["monte_carlo_results"]
    G = data["graph"]
    topo_order = data["topo_order"]
    runs = state["simulation_runs"]
    
    total_durations = []
    
    for _ in range(runs):
        simulated_lengths = {}
        for node in topo_order:
            node_data = G.nodes[node]
            sampled_hours = random.triangular(node_data["opt"], node_data["pess"], node_data["ml"])  # (low, high, mode)
            
            preds = list(G.predecessors(node))
            if not preds:
                simulated_lengths[node] = sampled_hours
            else:
                simulated_lengths[node] = sampled_hours + max(simulated_lengths[p] for p in preds)
                
        total_durations.append(max(simulated_lengths.values()))
        
    total_durations.sort()
    p50 = total_durations[int(runs * 0.50)]
    p85 = total_durations[int(runs * 0.85)]
    p95 = total_durations[int(runs * 0.95)]
    
    simulation_summary = {
        "p50_duration": round(p50, 2),
        "p85_duration": round(p85, 2),
        "p95_duration": round(p95, 2),
        "raw_runs_count": runs
    }
    return {"monte_carlo_results": simulation_summary}

def probabilistic_risk_agent(state: MonteCarloState):
    """Evaluates schedule risk percentiles for organizational decision-making."""
    print("--- [Agent 3] Probabilistic Risk Evaluation Agent Running ---")
    res = state["monte_carlo_results"]
    p85 = res["p85_duration"]
    
    if p85 > 120:
        report = f"HIGH RISK: P85 completion estimate of {p85} hours indicates severe schedule variance vulnerability."
    else:
        report = f"STABLE: P85 completion estimate of {p85} hours remains within bounded operational limits."
        
    return {"risk_report": report}

def build_monte_carlo_pipeline():
    workflow = StateGraph(MonteCarloState)
    
    workflow.add_node("parser", probabilistic_parser_agent)
    workflow.add_node("simulator", monte_carlo_simulation_agent)
    workflow.add_node("risk_evaluator", probabilistic_risk_agent)
    
    workflow.set_entry_point("parser")
    workflow.add_edge("parser", "simulator")
    workflow.add_edge("simulator", "risk_evaluator")
    workflow.add_edge("risk_evaluator", END)
    
    return workflow.compile()

if __name__ == "__main__":
    app = build_monte_carlo_pipeline()
    
    sample_tasks_probabilistic = [
        {"id": 1, "name": "Architecture Blueprint", "opt": 15, "ml": 20, "pess": 30, "deps": []},
        {"id": 2, "name": "Core Pipeline Engine", "opt": 30, "ml": 40, "pess": 60, "deps": [1]},
        {"id": 3, "name": "Dashboard Interface", "opt": 15, "ml": 25, "pess": 40, "deps": [1]},
        {"id": 4, "name": "System Integration", "opt": 25, "ml": 35, "pess": 55, "deps": [2, 3]},
        {"id": 5, "name": "Risk Model Validation", "opt": 20, "ml": 30, "pess": 50, "deps": [2]}
    ]
    
    initial_state = {
        "raw_tasks": sample_tasks_probabilistic,
        "simulation_runs": 1000,
        "monte_carlo_results": {},
        "risk_report": ""
    }
    
    print("Running Probabilistic Multi-Agent Monte Carlo Pipeline...\n")
    result = app.invoke(initial_state)
    
    print("\n=== FINAL MONTE CARLO THESIS PIPELINE OUTPUT ===")
    print("Simulation Metrics:", result["monte_carlo_results"])
    print("Risk Assessment Report:", result["risk_report"])