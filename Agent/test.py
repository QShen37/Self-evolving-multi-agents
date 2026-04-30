# PlanningExecuteAgent.py
import sys
from pathlib import Path
import json
import networkx as nx

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm.gpt_chat import model, model_use_tool
from Prompt.AgentPrompt import AgentPrompt
from Agent.tools.retrieval_paper import *


def planner_agent(query, **kwargs):
    """
    将用户任务拆解为步骤计划
    输出格式：
    {
        "tasks": [
            {"id": "retrieval", "description": "..."},
            {"id": "analysis", "description": "..."},
            {"id": "reasoning", "description": "..."}
        ]
    }
    """
    plan = model(
        AgentPrompt.PlannerSystemPrompt,
        AgentPrompt.PlannerUserPrompt,
        query=query
    )

    try:
        return json.loads(plan)
    except:
        return {
            "tasks": [
                {"id": "retrieval", "description": query}
            ]
        }


# =========================
# 2. Retrieval Agent
# =========================
def retrieval_agent(query, plan=None, **kwargs):
    tools = [
        search_by_name,
        smart_search,
        filter_by_state,
        search_by_address,
        get_all_papers,
        filter_by_year_and_cite
    ]

    result = model_use_tool(
        AgentPrompt.RetrievalSystemPrompt,
        AgentPrompt.RetrievalUserPrompt,
        tools=tools,
        query_json=query
    )

    return result


# =========================
# 3. Analysis Agent
# =========================
def analysis_agent(query, retrieval=None, **kwargs):
    papers = retrieval if isinstance(retrieval, list) else []

    analyses = []
    for p in papers:
        res = model(
            AgentPrompt.AnalysisSystemPrompt,
            AgentPrompt.AnalysisUserPrompt,
            query=query,
            paper_text=p.get("title", "")
        )
        analyses.append({
            "title": p.get("title", ""),
            "analysis": res
        })

    return analyses


# =========================
# 4. Reasoning Agent
# =========================
def reasoning_agent(query, analysis=None, **kwargs):
    return model(
        AgentPrompt.ReasoningSystemPrompt,
        AgentPrompt.ReasoningUserPrompt,
        query=query,
        analyses=analysis
    )


# =========================
# 5. Reflection Agent
# =========================
def reflection_agent(query, reasoning=None, **kwargs):
    return model(
        AgentPrompt.ReflectionSystemPrompt,
        AgentPrompt.ReflectionUserPrompt,
        query=query,
        result=reasoning
    )


# =========================
# DAG Executor
# =========================
class PlanningExecuteDAG:
    def __init__(self):
        self.graph = nx.DiGraph()
        self.state = {}

    def add_node(self, name, func, deps=None):
        if deps is None:
            deps = []

        self.graph.add_node(name, func=func)

        for dep in deps:
            self.graph.add_edge(dep, name)

    def run(self, query):
        self.state = {
            "query": query,
            "trace": []
        }

        for node in nx.topological_sort(self.graph):
            func = self.graph.nodes[node]["func"]
            deps = list(self.graph.predecessors(node))

            print(f"\n🚀 执行节点: {node}")

            inputs = {d: self.state[d] for d in deps if d in self.state}
            inputs["query"] = query

            print("📥 输入:")
            print(inputs)

            output = func(**inputs)

            print("📤 输出:")
            print(output)

            self.state[node] = output

            self.state["trace"].append({
                "node": node,
                "inputs": inputs,
                "output": output
            })

        return self.state

    def show_trace(self):
        for step in self.state["trace"]:
            print(f"\n==== {step['node']} ====")
            print("INPUT:", step["inputs"])
            print("OUTPUT:", step["output"])


# =========================
# Build Workflow
# =========================
def build_planning_execute_system():
    dag = PlanningExecuteDAG()

    # 总控规划器
    dag.add_node("planner", planner_agent)

    # 执行层
    dag.add_node("retrieval", retrieval_agent, ["planner"])
    dag.add_node("analysis", analysis_agent, ["retrieval"])
    # dag.add_node("reasoning", reasoning_agent, ["analysis"])
    # dag.add_node("reflection", reflection_agent, ["reasoning"])

    return dag


# =========================
# Main
# =========================
if __name__ == "__main__":
    system = build_planning_execute_system()

    result = system.run(
        "帮我搜索2025年后的多智能体研究论文，并分析其研究方向和可信度"
    )

    print("\n✅ 最终结果:")
    print(result["reflection"])