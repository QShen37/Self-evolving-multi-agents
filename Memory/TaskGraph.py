# 任务图，保留输入的任务节点，记录任务的embedding记录到向量数据库
import os
import uuid
import json

from dataclasses import dataclass, field
from langchain_core.documents import Document
from langchain_chroma import Chroma
from utils import EmbeddingFunc
from PrePruneNode_mmlu import prepruneNode

import networkx as nx

os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"


@dataclass
class TaskGraph:
    persist_directory: str = "../Memory/task_db"

    # 这些在 __init__ 里初始化
    main_memory: Chroma = field(init=False)
    embedding_func: EmbeddingFunc = field(init=False)
    graph: nx.Graph = field(init=False)

    def __post_init__(self):
        """
        初始化：
        - embedding
        - 向量数据库
        - 图结构
        """
        self.embedding_func = EmbeddingFunc()

        self.main_memory = Chroma(
            embedding_function=self.embedding_func,
            persist_directory=self.persist_directory
        )

        self.graph = nx.Graph()

        # 从数据库恢复任务
        all_tasks = self.main_memory.get()
        if all_tasks and 'documents' in all_tasks:
            for task_name in all_tasks['documents']:
                self.graph.add_node(task_name)

    def add_task_with_agents(self, task: str, agent_num: int = 3):
        if task in self.graph:
            return

        self.graph.add_node(task)

        selected_agents = prepruneNode(task, 'mmlu')
        agents = [name for name,_ in selected_agents]

        doc = Document(
            page_content=task,
            metadata={
                'type': 'task',
                'agents': json.dumps(agents)
            }
        )

        self.main_memory.add_documents([doc], ids=[str(uuid.uuid4())])

    def get_similar_tasks_with_agents(
        self,
        query: str,
        top_k: int = 3,
        add_to_db: bool = True
    ):
        docs = self.main_memory.similarity_search(query, k=top_k)

        results = []
        for doc in docs:
            agents = []
            if "agents" in doc.metadata:
                try:
                    agents = json.loads(doc.metadata["agents"])
                except:
                    pass

            results.append({
                "task": doc.page_content,
                "agents": agents
            })

        if add_to_db:
            self.add_task_with_agents(query)

        return results


# if __name__ == "__main__":
#     tg = TaskGraph()   # ✅ 自动初始化数据库
#
#     query = "写一个 Java 爬虫"
#
#     results = tg.get_similar_tasks_with_agents(query, top_k=2)
#
#     print(f"\n查询任务: {query}")
#     for i, item in enumerate(results):
#         print(f"{i+1}. 任务: {item['task']}")
#         print(f"   Agents: {item['agents']}")
