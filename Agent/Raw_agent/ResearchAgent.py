import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm.gpt_chat import model, model_use_tool
from Agent.Raw_agent.DAGController import AgentDAG
from Prompt.AgentPrompt import AgentPrompt
from Agent.tools.retrieval_paper import *

def query_agent(query, **kwargs):
    return model(
        AgentPrompt.QuerySystemPrompt,
        AgentPrompt.QueryUserPrompt,
        query=query
    )


def retrieval_agent(query_json, **kwargs):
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
        query_json=query_json
    )

    return result

def credibility_agent(query, papers, **kwargs):
    return model(
        AgentPrompt.CredibilitySystemPrompt,
        AgentPrompt.CredibilityUserPrompt,
        query=query,
        papers=papers
    )

def analysis_agent(query, papers, **kwargs):
    if isinstance(papers, str):
        raise ValueError("papers 不能是 string")

    results = []
    for p in papers:
        if not isinstance(p, dict):
            continue

        res = model(
            AgentPrompt.AnalysisSystemPrompt,
            AgentPrompt.AnalysisUserPrompt,
            query=query,
            paper_text=p.get("title", "")
        )
        results.append(res)

    return results

def reasoning_agent(query, analyses, **kwargs):
    return model(
        AgentPrompt.ReasoningSystemPrompt,
        AgentPrompt.ReasoningUserPrompt,
        query=query,
        analyses=analyses
    )

def reflection_agent(query, result, feedback="", **kwargs):
    return model(
        AgentPrompt.ReflectionSystemPrompt,
        AgentPrompt.ReflectionUserPrompt,
        query=query,
        result=result,
        feedback=feedback
    )

def build_dag():
    DAG = AgentDAG()

    DAG.add_node("query", query_agent)
    DAG.add_node("retrieval", retrieval_agent, ["query"])
    # DAG.add_node("credibility", credibility_agent, ["retrieval"])
    # DAG.add_node("analysis", analysis_agent, ["retrieval"])
    # DAG.add_node("reasoning", reasoning_agent, ["analysis"])
    # DAG.add_node("reflection", reflection_agent, ["reasoning"])

    # DAG.visualize()

    return DAG

if __name__ == "__main__":
    dag = build_dag()

    result = dag.run("帮我搜索一篇多智能体方向的Paper，要求是2025年以后的。")
    # dag.show_trace()
    print("\n✅ 最终输出:\n")
    print(result["retrieval"])

