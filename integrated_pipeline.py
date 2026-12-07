import networkx as nx
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Any

class ThesisState(TypedDict):
    raw_tasks: List[Dict[str, Any]]
    dag_metrics: Dict[str, Any]
    risk_report: str

def parser_agent(state: ThesisState):
    """Parses raw input tasks and builds the NetworkX Directed Acyclic Graph."""
    print("--- [Agent 1] DAG Parser & Validator Agent ---")
    tasks = state["raw_tasks"]
    
    G = nx.DiGraph()
    for task in tasks:
        G.add_node(task["id"], name=task["name"], hours=task["hours"])
        for dep in task["deps"]:
            G.add_edge(dep, task["id"])
            
    if not nx.is_directed_acyclic_graph(G):
        raise ValueError("Cycle detected in task dependencies!")
        
    topo_order = list(nx.topological_sort(G))
    return {"dag_metrics": {"graph": G, "topo_order": topo_order}}

def analysis_agent(state: ThesisState):
    """Computes true critical path and project duration using NetworkX."""
    print("--- [Agent 2] Critical Path Analysis Agent ---")
    metrics = state["dag_metrics"]
    G = metrics["graph"]
    topo_order = metrics["topo_order"]
    
    path_lengths = {}
    for node in topo_order:
        node_hours = G.nodes[node]["hours"]
        preds = list(G.predecessors(node))
        if not preds:
            path_lengths[node] = node_hours
        else:
            path_lengths[node] = node_hours + max(path_lengths[p] for p in preds)
            
    max_duration = max(path_lengths.values()) if path_lengths else 0
    
    # Store serializable metrics for downstream agents
    metrics_summary = {
        "topo_order": topo_order,
        "total_duration": max_duration,
        "path_breakdown": {node: G.nodes[node]["name"] for node in topo_order}
    }
    return {"dag_metrics": metrics_summary}

def risk_agent(state: ThesisState):
    """Evaluates project risks based on dynamic graph metrics."""
    print("--- [Agent 3] Predictive Risk Assessment Agent ---")
    metrics = state["dag_metrics"]
    duration = metrics["total_duration"]
    
    if duration > 100:
        assessment = f"CRITICAL: Project duration of {duration} hours exceeds target risk threshold. Recommend parallelizing bottleneck tasks."
    else:
        assessment = f"OPTIMIZED: Project duration of {duration} hours is within acceptable operational variance."
        
    return {"risk_report": assessment}

def build_integrated_pipeline():
    workflow = StateGraph(ThesisState)
    
    workflow.add_node("parser", parser_agent)
    workflow.add_node("analyzer", analysis_agent)
    workflow.add_node("risk", risk_agent)
    
    workflow.set_entry_point("parser")
    workflow.add_edge("parser", "analyzer")
    workflow.add_edge("analyzer", "risk")
    workflow.add_edge("risk", END)
    
    return workflow.compile()

if __name__ == "__main__":
    app = build_integrated_pipeline()
    
    # Define a realistic thesis test payload with explicit dependencies
    sample_tasks = [
        {"id": 1, "name": "System Architecture & Schema", "hours": 25, "deps": []},
        {"id": 2, "name": "Core Pipeline Backend", "hours": 40, "deps": [1]},
        {"id": 3, "name": "UI Wireframing", "hours": 20, "deps": [1]},
        {"id": 4, "name": "Frontend Integration", "hours": 35, "deps": [2, 3]},
        {"id": 5, "name": "Predictive Risk Model Evaluation", "hours": 30, "deps": [2]}
    ]
    
    initial_state = {
        "raw_tasks": sample_tasks,
        "dag_metrics": {},
        "risk_report": ""
    }
    
    print("Running Integrated Multi-Agent DAG Pipeline...\n")
    result = app.invoke(initial_state)
    
    print("\n=== FINAL INTEGRATED THESIS PIPELINE OUTPUT ===")
    print("Topological Execution Order:", result["dag_metrics"]["topo_order"])
    print("Calculated Critical Path Duration:", result["dag_metrics"]["total_duration"], "hours")
    print("Risk Assessment Report:", result["risk_report"])