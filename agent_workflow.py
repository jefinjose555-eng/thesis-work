import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, END

# Define the shared state structure that gets passed between agents
class AgentState(TypedDict):
    raw_requirements: str
    parsed_tasks: list
    graph_analysis: dict
    risk_assessment: str

# Define Agent 1: Requirement Parsing Agent
def requirement_parser_agent(state: AgentState):
    """Simulates an LLM/Agent reading unstructured requirements and extracting tasks."""
    print("--- [Agent 1] Requirement Parsing Agent Running ---")
    raw_text = state["raw_requirements"]
    
    # In a full deployment, an LLM call happens here. For our thesis prototype, 
    # we simulate structured extraction based on the text:
    extracted = [
        {"id": 1, "name": "API Authentication Module", "hours": 20, "deps": []},
        {"id": 2, "name": "Dashboard UI Components", "hours": 30, "deps": [1]},
        {"id": 3, "name": "Risk Prediction Model Integration", "hours": 45, "deps": [2]}
    ]
    return {"parsed_tasks": extracted}

# Define Agent 2: Graph Dependency & Bottleneck Agent
def graph_dependency_agent(state: AgentState):
    """Analyzes task dependencies and computes the critical path."""
    print("--- [Agent 2] Graph Dependency Agent Running ---")
    tasks = state["parsed_tasks"]
    
    # Simulate critical path calculation
    total_hours = sum(t["hours"] for t in tasks)
    critical_path = [t["name"] for t in tasks] # Simplified sequential dependency
    
    analysis = {
        "critical_path": critical_path,
        "total_estimated_hours": total_hours,
        "bottleneck_detected": "Risk Prediction Model Integration (High hours & late stage)"
    }
    return {"graph_analysis": analysis}

# Define Agent 3: Risk Assessment Agent
def risk_assessment_agent(state: AgentState):
    """Evaluates project variance risk and provides mitigation strategies."""
    print("--- [Agent 3] Risk Assessment Agent Running ---")
    analysis = state["graph_analysis"]
    
    # Evaluate risk based on total hours and critical path
    if analysis["total_estimated_hours"] > 80:
        risk_level = "HIGH RISK: Schedule variance likely due to deep sequential dependencies."
    else:
        risk_level = "MODERATE RISK: Manageable timeline."
        
    return {"risk_assessment": risk_level}

# Build the LangGraph Multi-Agent State Machine Workflow
def build_multi_agent_pipeline():
    workflow = StateGraph(AgentState)

    # Add nodes (agents)
    workflow.add_node("parser_agent", requirement_parser_agent)
    workflow.add_node("dependency_agent", graph_dependency_agent)
    workflow.add_node("risk_agent", risk_assessment_agent)

    # Define edges (execution flow)
    workflow.set_entry_point("parser_agent")
    workflow.add_edge("parser_agent", "dependency_agent")
    workflow.add_edge("dependency_agent", "risk_agent")
    workflow.add_edge("risk_agent", END)

    return workflow.compile()

# --- Execution ---
if __name__ == "__main__":
    app = build_multi_agent_pipeline()
    
    initial_input = {
        "raw_requirements": "Build an AI-powered risk tracking web application with secure login, dynamic dashboards, and predictive ML backends.",
        "parsed_tasks": [],
        "graph_analysis": {},
        "risk_assessment": ""
    }
    
    print("Executing Multi-Agent DAG Pipeline...\n")
    final_state = app.invoke(initial_input)
    
    print("\n=== FINAL MULTI-AGENT THESIS PIPELINE OUTPUT ===")
    print("Parsed Tasks:", final_state["parsed_tasks"])
    print("Graph & Bottleneck Analysis:", final_state["graph_analysis"])
    print("Risk Assessment Result:", final_state["risk_assessment"])