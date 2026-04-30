import os
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from llm.gpt_chat import model_use_tool, model
from Prompt.AgentPrompt import AgentPrompt
from tools.retrieval_paper import *
from tools.analysis_paper import *
from RAG.query import RagService


class ResearchAgent():
    def __init__(self):
        pass

    # =========================
    # Planner Agent
    # =========================
    def planner_agent(query, **kwargs):
        """
        将用户任务拆解为步骤计划
        """
        plan = model(
            AgentPrompt.PlannerSystemPrompt,
            AgentPrompt.PlannerUserPrompt,
            query=query
        )

        try:
            return json.loads(plan)
        except:
            # 默认加入RAG步骤
            return {
                "tasks": [
                    {"id": "rag", "description": "先从本地知识库检索相关资料"},
                    {"id": "retrieval", "description": query},
                    {"id": "analysis", "description": "分析论文"},
                    {"id": "conclude", "description": "总结结果"}
                ]
            }

    # =========================
    # RAG Agent
    # =========================
    def RAGAgent(query, plan=None, **kwargs):
        """
        从本地知识库中先获取参考资料
        """
        rag = RagService()

        result = rag.chain.invoke(
            {
                "input": query,
                "history": []
            },
            config={"configurable": {"session_id": "research_session"}}
        )

        return {
            "rag_result": result
        }

    # =========================
    # Retrieval Agent
    # =========================
    def retrieval_agent(query, plan=None, rag=None, **kwargs):
        """
        外部论文检索 + RAG上下文增强
        """
        tools = [
            search_by_name,
            smart_search,
            filter_by_state,
            search_by_address,
            get_all_papers,
            filter_by_year_and_cite
        ]

        rag_context = ""
        if rag and isinstance(rag, dict):
            rag_context = rag.get("rag_result", "")

        enhanced_query = f"""
用户原始问题：
{query}

本地知识库参考资料：
{rag_context}

请结合以上内容执行论文检索。
"""

        result = model_use_tool(
            AgentPrompt.RetrievalSystemPrompt,
            AgentPrompt.RetrievalUserPrompt,
            tools=tools,
            query_json=enhanced_query
        )

        return result

    # =========================
    # Analysis Agent
    # =========================
    def analysis_agent(query, retrieval=None, rag=None, **kwargs):
        """
        逐篇分析论文，同时结合RAG资料
        """
        tools = [
            inspect_paper_structure,
            read_paper_content,
            read_code_files,
            analyze_single_paper
        ]

        papers = retrieval if isinstance(retrieval, list) else []

        rag_context = ""
        if rag and isinstance(rag, dict):
            rag_context = rag.get("rag_result", "")

        analyses = []

        for p in papers:
            res = model_use_tool(
                AgentPrompt.AnalysisSystemPrompt,
                AgentPrompt.AnalysisUserPrompt,
                tools=tools,
                paper_text=f"""
用户提问：
{query}

本地知识库资料：
{rag_context}

检索论文：
{p.get('title', '')}

论文地址：
{p.get('source', '')}
"""
            )

            analyses.append({
                "title": p.get("title", ""),
                "analysis": res
            })

        return analyses

    # =========================
    # Reasoning Agent
    # =========================
    def reasoning_agent(query, analysis=None, rag=None, **kwargs):
        rag_context = ""
        if rag and isinstance(rag, dict):
            rag_context = rag.get("rag_result", "")

        return model(
            AgentPrompt.ReasoningSystemPrompt,
            AgentPrompt.ReasoningUserPrompt,
            query=query,
            analyses=analysis,
            rag_context=rag_context
        )

    # =========================
    # Reflection Agent
    # =========================
    def reflection_agent(query, reasoning=None, **kwargs):
        return model(
            AgentPrompt.ReflectionSystemPrompt,
            AgentPrompt.ReflectionUserPrompt,
            query=query,
            result=reasoning
        )

    # =========================
    # Conclude Agent
    # =========================
    def conclude_agent(query, analysis=None, rag=None, **kwargs):
        rag_context = ""
        if rag and isinstance(rag, dict):
            rag_context = rag.get("rag_result", "")

        return model(
            AgentPrompt.ConcludeSystemPrompt,
            AgentPrompt.ConcludeUserPrompt,
            query=query,
            result=analysis,
            rag_context=rag_context
        )