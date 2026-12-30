import networkx as nx
import random
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Any

class AdaptiveState(TypedDict):
    raw_tasks: List[Dict[str, Any]]
    simulation_runs: int
    iteration_count: int
    dag_metrics: Dict[str, Any]
    risk_report: str
    optimization_log: List[str]

def adaptive_parser_agent(state: AdaptiveState):
    """Parses tasks and builds the initial Directed Acyclic Graph."""
    print("--- [Agent 1] Adaptive DAG Parser Running ---")
    tasks = state["raw_tasks"]
    
    G = nx.DiGraph()
    for task in tasks:
        G.add_node(
            task["id"], 
            name=task["name"], 
            opt=task["opt"], 
            ml=task["ml"], 
            pess=task["pess"],
            crashed=task.get("crashed", False)
        )
        for dep in task["deps"]:
            G.add_edge(dep, task["id"])
            
    if not nx.is_directed_acyclic_graph(G):
        raise ValueError("Cycle detected in task dependencies!")
        
    return {"dag_metrics": {"graph": G, "topo_order": list(nx.topological_sort(G))}}

def adaptive_simulation_agent(state: AdaptiveState):
    """Simulates project completion duration using current graph parameters."""
    print("--- [Agent 2] Adaptive Simulation Agent Running ---")
    data = state["dag_metrics"]
    G = data["graph"]
    topo_order = data["topo_order"]
    runs = state["simulation_runs"]
    
    total_durations = []
    
    for _ in range(runs):
        simulated_lengths = {}
        for node in topo_order:
            node_data = G.nodes[node]
            # If task was crashed by optimizer, reduce duration variance
            multiplier = 0.8 if node_data["crashed"] else 1.0
            # random.triangular(low, high, mode): bounds are O and P, the mode is M
            sampled_hours = random.triangular(
                node_data["opt"] * multiplier,
                node_data["pess"] * multiplier,
                node_data["ml"] * multiplier
            )
            
            preds = list(G.predecessors(node))
            if not preds:
                simulated_lengths[node] = sampled_hours
            else:
                simulated_lengths[node] = sampled_hours + max(simulated_lengths[p] for p in preds)
                
        total_durations.append(max(simulated_lengths.values()))
        
    total_durations.sort()
    p85 = total_durations[int(runs * 0.85)]
    
    data["p85_duration"] = round(p85, 2)
    return {"dag_metrics": data}

def optimization_decision_agent(state: AdaptiveState):
    """Evaluates risk and autonomously crashes critical bottleneck tasks if needed."""
    print("--- [Agent 3] Dynamic Optimization & Policy Agent Running ---")
    data = state["dag_metrics"]
    G = data["graph"]
    p85 = data["p85_duration"]
    iterations = state["iteration_count"]
    log = state.get("optimization_log", [])
    
    target_threshold = 100.0
    
    if p85 > target_threshold and iterations < 2:
        log.append(f"Iteration {iterations + 1}: P85 duration ({p85} hrs) breached target threshold ({target_threshold} hrs). Triggering task crashing.")
        
        # Identify longest duration node to crash (simplify critical bottleneck)
        node_hours = {node: G.nodes[node]["ml"] for node in data["topo_order"] if not G.nodes[node]["crashed"]}
        if node_hours:
            bottleneck_node = max(node_hours, key=node_hours.get)
            G.nodes[bottleneck_node]["crashed"] = True
            log.append(f"Action: Crashed task ID {bottleneck_node} ('{G.nodes[bottleneck_node]['name']}').")
            
        return {
            "iteration_count": iterations + 1,
            "dag_metrics": {"graph": G, "topo_order": data["topo_order"]},
            "optimization_log": log,
            "risk_report": "RE-OPTIMIZING"
        }
    else:
        if p85 <= target_threshold:
            report = f"OPTIMIZED & STABLE: Final P85 duration of {p85} hours successfully achieved within target limits."
        else:
            report = f"WARNING: Maximum optimization iterations reached. P85 duration remains at {p85} hours."
            
        log.append(report)
        return {
            "risk_report": report,
            "optimization_log": log
        }

def should_loop(state: AdaptiveState):
    """Conditional routing edge for LangGraph feedback loop."""
    if state["risk_report"] == "RE-OPTIMIZING":
        return "simulator"
    return END

def build_adaptive_pipeline():
    workflow = StateGraph(AdaptiveState)
    
    workflow.add_node("parser", adaptive_parser_agent)
    workflow.add_node("simulator", adaptive_simulation_agent)
    workflow.add_node("optimizer", optimization_decision_agent)
    
    workflow.set_entry_point("parser")
    workflow.add_edge("parser", "simulator")
    workflow.add_edge("simulator", "optimizer")
    
    # Conditional feedback routing back to simulator if re-optimization is required
    workflow.add_conditional_edges(
        "optimizer",
        should_loop,
        {
            "simulator": "simulator",
            END: END
        }
    )
    
    return workflow.compile()

if __name__ == "__main__":
    app = build_adaptive_pipeline()
    
    sample_tasks_adaptive = [
        {"id": 1, "name": "Architecture Blueprint", "opt": 15, "ml": 20, "pess": 30, "deps": []},
        {"id": 2, "name": "Core Pipeline Engine", "opt": 30, "ml": 45, "pess": 65, "deps": [1]},
        {"id": 3, "name": "Dashboard Interface", "opt": 15, "ml": 25, "pess": 40, "deps": [1]},
        {"id": 4, "name": "System Integration", "opt": 25, "ml": 35, "pess": 55, "deps": [2, 3]},
        {"id": 5, "name": "Risk Model Validation", "opt": 20, "ml": 30, "pess": 50, "deps": [2]}
    ]
    
    initial_state = {
        "raw_tasks": sample_tasks_adaptive,
        "simulation_runs": 500,
        "iteration_count": 0,
        "dag_metrics": {},
        "risk_report": "",
        "optimization_log": []
    }
    
    print("Running Adaptive Multi-Agent Closed-Loop Pipeline...\n")
    result = app.invoke(initial_state)
    
    print("\n=== FINAL ADAPTIVE THESIS PIPELINE OUTPUT ===")
    print("Optimization Log:")
    for entry in result["optimization_log"]:
        print(f" - {entry}")
    print("\nFinal Risk Report:", result["risk_report"])