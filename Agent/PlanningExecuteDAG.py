import networkx as nx

class PlanningExecuteDAG:
    def __init__(self):
        self.graph = nx.DiGraph()
        self.state = {}
        self.callbacks = None

    # =========================
    # 注册回调函数（用于UI实时更新）
    # =========================
    def set_callbacks(self, callbacks):
        self.callbacks = callbacks

    # =========================
    # 触发事件通知
    # =========================
    def notify(self, event, data):
        if self.callbacks:
            self.callbacks(event, data)

    # =========================
    # 添加节点
    # =========================
    def add_node(self, name, func, deps=None):
        """
        name: 节点名称
        func: 对应执行函数
        deps: 前置依赖节点列表
        """
        if deps is None:
            deps = []

        # 添加节点
        self.graph.add_node(name, func=func)

        # 添加依赖边
        for dep in deps:
            self.graph.add_edge(dep, name)

    # =========================
    # 执行 DAG
    # =========================
    def run(self, query):
        self.state = {
            "query": query,
            "trace": []
        }

        # 拓扑排序执行
        for node in nx.topological_sort(self.graph):

            # 通知开始执行
            self.notify("node_start", node)

            func = self.graph.nodes[node]["func"]
            deps = list(self.graph.predecessors(node))

            # 收集依赖结果
            inputs = {
                d: self.state[d]
                for d in deps
                if d in self.state
            }

            inputs["query"] = query

            # 通知输入
            self.notify("node_input", {
                "node": node,
                "input": inputs
            })

            try:
                output = func(**inputs)

            except TypeError:
                # 兼容部分函数签名不规范情况
                if len(inputs) == 1:
                    output = func(list(inputs.values())[0])
                else:
                    output = func(inputs)

            # 保存状态
            self.state[node] = output

            # 通知输出
            self.notify("node_end", {
                "node": node,
                "output": output
            })

            # 保存trace
            self.state["trace"].append({
                "node": node,
                "inputs": inputs,
                "output": output
            })

        # 全部完成
        self.notify("done", self.state)

        return self.state

    # =========================
    # 查看完整执行轨迹
    # =========================
    def show_trace(self):
        for step in self.state.get("trace", []):
            print(f"\n==== {step['node']} ====")
            print("INPUT:", step["inputs"])
            print("OUTPUT:", step["output"])

    # =========================
    # 可视化 DAG 图
    # =========================
    def visualize(self):
        import matplotlib.pyplot as plt

        plt.figure(figsize=(12, 8))

        try:
            pos = nx.nx_pydot.graphviz_layout(
                self.graph,
                prog="dot"
            )
        except:
            pos = nx.spring_layout(self.graph)

        nx.draw_networkx_nodes(
            self.graph,
            pos,
            node_size=2500,
            node_color="lightblue"
        )

        nx.draw_networkx_edges(
            self.graph,
            pos,
            arrowstyle="->",
            arrowsize=20
        )

        nx.draw_networkx_labels(
            self.graph,
            pos,
            font_size=10
        )

        plt.title("Planning & Execute Multi-Agent DAG")
        plt.axis("off")
        plt.show()