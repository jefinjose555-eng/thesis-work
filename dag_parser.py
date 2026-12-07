import networkx as nx

class SoftwareDAGParser:
    def __init__(self):
        # Initialize a directed graph G = (V, E)
        self.dag = nx.DiGraph()

    def add_task(self, task_id, name, estimated_hours, risk_score=0.0):
        """Adds a vertex (V) to the graph with attributes."""
        self.dag.add_node(task_id, name=name, hours=estimated_hours, risk=risk_score)

    def add_dependency(self, predecessor_id, successor_id):
        """Adds a directed edge (E) representing task dependency (pred -> succ)."""
        self.dag.add_edge(predecessor_id, successor_id)

    def validate_and_analyze(self):
        """Validates the DAG and computes critical path and topological order."""
        if not nx.is_directed_acyclic_graph(self.dag):
            raise ValueError("Error: The task graph contains a cycle! Tasks cannot depend on each other circularly.")
        
        topo_order = list(nx.topological_sort(self.dag))
        
        path_lengths = {}
        for node in topo_order:
            node_hours = self.dag.nodes[node]['hours']
            preds = list(self.dag.predecessors(node))
            if not preds:
                path_lengths[node] = node_hours
            else:
                path_lengths[node] = node_hours + max(path_lengths[p] for p in preds)
                
        max_duration = max(path_lengths.values())
        
        return {
            "topological_order": topo_order,
            "estimated_project_duration_hours": max_duration
        }

if __name__ == "__main__":
    project_graph = SoftwareDAGParser()

    # Adding Vertices (V): Tasks with estimated hours
    project_graph.add_task(task_id=1, name="Requirements Analysis", estimated_hours=16)
    project_graph.add_task(task_id=2, name="Database Schema Design", estimated_hours=24)
    project_graph.add_task(task_id=3, name="Multi-Agent Pipeline Core", estimated_hours=40)
    project_graph.add_task(task_id=4, name="DAG Optimization Module", estimated_hours=32)
    project_graph.add_task(task_id=5, name="Benchmarking & Evaluation", estimated_hours=20)

    # Adding Directed Edges (E): Dependencies
    project_graph.add_dependency(1, 2)
    project_graph.add_dependency(2, 3)
    project_graph.add_dependency(3, 4)
    project_graph.add_dependency(4, 5)

    results = project_graph.validate_and_analyze()
    print("Topological Execution Order of Tasks:", results["topological_order"])
    print("Minimum Project Duration (Critical Path):", results["estimated_project_duration_hours"], "hours")