import networkx as nx

class AgentDAG:
    def __init__(self):
        self.graph = nx.DiGraph()
        self.state = {}

    def add_node(self, name, func, deps=None):
        if deps is None:
            deps = []
        self.graph.add_node(name, func=func)
        for d in deps:
            self.graph.add_edge(d, name)

    def run(self, query: str):
        self.state = {
            "query": query,
            "trace": []
        }

        for node in nx.topological_sort(self.graph):
            func = self.graph.nodes[node]["func"]
            deps = list(self.graph.predecessors(node))

            print(f"\n🚀 正在运行: {node}")

            inputs = {d: self.state[d] for d in deps if d in self.state}
            inputs["query"] = self.state["query"]

            print(f"📥 [{node}] 输入:")
            print(inputs)

            try:
                output = func(**inputs)
            except TypeError:
                if len(inputs) == 1:
                    output = func(list(inputs.values())[0])
                else:
                    output = func(inputs)

            print(f"📤 [{node}] 输出:")
            print(output)

            self.state[node] = output

            self.state["trace"].append({
                "node": node,
                "inputs": inputs,
                "output": output
            })

        return self.state

    def visualize(self):
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 6))

        try:
            pos = nx.nx_pydot.graphviz_layout(self.graph, prog="dot")
        except:
            pos = nx.spring_layout(self.graph)

        nx.draw_networkx_nodes(self.graph, pos, node_size=2000, node_color="lightblue")
        nx.draw_networkx_edges(self.graph, pos, arrowstyle="->", arrowsize=20)
        nx.draw_networkx_labels(self.graph, pos, font_size=10)

        plt.title("多智能体 DAG 工作流")
        plt.axis("off")
        plt.show()