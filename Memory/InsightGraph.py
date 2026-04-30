import os
import sys
import re
import random
import sqlite3
from typing import Dict, List
from dataclasses import dataclass, field
from langchain_chroma import Chroma
from llm import gpt_chat

from utils import EmbeddingFunc

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from prompt.prompt import MMLUPromptSet
from prompt.helper_prompt import GMemoryPrompt


@dataclass
class InsightGraph:
    # ===== 数据库地址 =====
    db_root: str = "./Memory"
    # 向量数据库路径
    raw_insight_path: str = "./Memory/vector_raw_insights"
    summary_insight_path: str = "./Memory/vector_summary_insights"
    # 关系数据库路径
    sqlite_path: str = "./Memory/agent_data.db"

    # ===== 运行时缓存 =====
    description_cache: Dict[str, str] = field(default_factory=dict)
    prompt_cache: Dict[str, str] = field(default_factory=dict)
    agent_reflection_buffer: Dict[str, str] = field(default_factory=dict)
    pending_insights: Dict[str, List[str]] = field(default_factory=dict)

    def __post_init__(self):
        os.makedirs(self.db_root, exist_ok=True)
        self.embedding_func = EmbeddingFunc()

        # 1. 初始化两个独立的向量数据库
        self.raw_insight_db = Chroma(
            embedding_function=self.embedding_func,
            persist_directory=self.raw_insight_path
        )
        self.summary_insight_db = Chroma(
            embedding_function=self.embedding_func,
            persist_directory=self.summary_insight_path
        )

        # 2. 初始化 SQLite 关系数据库
        self._init_sqlite()

        # 3. 加载数据到缓存
        self._load_all_from_db()

    # =========================
    # 🔹 数据库底层管理
    # =========================

    def _init_sqlite(self):
        conn = sqlite3.connect(self.sqlite_path)
        cursor = conn.cursor()
        # 存储角色信息
        cursor.execute('''CREATE TABLE IF NOT EXISTS agents
                          (
                              role
                              TEXT
                              PRIMARY
                              KEY,
                              prompt
                              TEXT,
                              description
                              TEXT
                          )''')
        # 存储待处理的 Insight 缓冲区 (用于实现 hop 逻辑)
        cursor.execute('''CREATE TABLE IF NOT EXISTS pending_buffer
                          (
                              id
                              INTEGER
                              PRIMARY
                              KEY
                              AUTOINCREMENT,
                              role
                              TEXT,
                              insight
                              TEXT
                          )''')
        # 存储反射缓冲区
        cursor.execute('''CREATE TABLE IF NOT EXISTS reflection_buffer
                          (
                              role
                              TEXT
                              PRIMARY
                              KEY,
                              content
                              TEXT
                          )''')
        conn.commit()
        conn.close()

    def _load_all_from_db(self):
        conn = sqlite3.connect(self.sqlite_path)
        cursor = conn.cursor()

        # 加载角色
        cursor.execute("SELECT role, prompt, description FROM agents")
        rows = cursor.fetchall()
        if not rows:
            # 初始引导
            tool = MMLUPromptSet()
            roles = ['Mathematician', 'Biologist', 'Ethicist', 'Doctor']
            for r in roles:
                p = tool.get_descriptions().get(r, "")
                d = tool.get_role_label().get(r, "")
                cursor.execute("INSERT INTO agents VALUES (?, ?, ?)", (r, p, d))
            conn.commit()
            self._load_all_from_db()  # 递归加载
        else:
            for r, p, d in rows:
                self.prompt_cache[r] = p
                self.description_cache[r] = d

        # 加载缓冲区
        cursor.execute("SELECT role, insight FROM pending_buffer")
        for r, ins in cursor.fetchall():
            if r not in self.pending_insights: self.pending_insights[r] = []
            self.pending_insights[r].append(ins)

        # 加载反射缓存
        cursor.execute("SELECT role, content FROM reflection_buffer")
        for r, c in cursor.fetchall():
            self.agent_reflection_buffer[r] = c

        conn.close()

    # =========================
    # 🔹 核心业务逻辑
    # =========================

    def get_role_raw_des(self, agent_role: str):
        return self.description_cache.get(agent_role, "")

    def get_role_des(self, agent_role: str):
        conn = sqlite3.connect(self.sqlite_path)
        cursor = conn.cursor()

        cursor.execute("SELECT description FROM agents WHERE role = ?", (agent_role,))
        result = cursor.fetchone()

        conn.close()

        return result[0] if result else ""

    def get_role_raw_prompt(self, agent_role: str):
        return self.prompt_cache.get(agent_role, "")

    def get_role_prompt(self, agent_role: str):
        conn = sqlite3.connect(self.sqlite_path)
        cursor = conn.cursor()

        cursor.execute("SELECT prompt FROM agents WHERE role = ?", (agent_role,))
        result = cursor.fetchone()

        conn.close()

        return result[0] if result else ""

    def get_answer(self, agent_role: str, agent_role_prompt: str, task: str):
        system_prompt = f"You are an AI agent. Role:{agent_role}. Role Description:{agent_role_prompt}"
        return gpt_chat(system_prompt, f"Current Task: {task}")

    def get_agent_insight(self, agent_role_des: str, agent_prompt: str, task: str, answer: str) -> str:
        filled_user_prompt = GMemoryPrompt.conclude_user_prompt.format(
            task=task, role_description=agent_role_des, agent_prompt=agent_prompt, answer=answer
        )
        return gpt_chat(GMemoryPrompt.conclude_system_prompt, filled_user_prompt)

    def add_and_check_insight(self, agent, task, insight_item, hop, **kwargs):
        print(f"🟢 [ADD INSIGHT] Agent={agent}")

        # 1. 存入原始 Insight 向量库
        self.raw_insight_db.add_texts(
            texts=[insight_item],
            metadatas=[{"agent": agent, "task": task, "type": "raw"}]
        )

        # 2. 存入 SQLite 缓冲区
        conn = sqlite3.connect(self.sqlite_path)
        cursor = conn.cursor()
        cursor.execute("INSERT INTO pending_buffer (role, insight) VALUES (?, ?)", (agent, insight_item))
        conn.commit()
        conn.close()

        # 更新本地缓存
        if agent not in self.pending_insights: self.pending_insights[agent] = []
        self.pending_insights[agent].append(insight_item)

        print(f"Buffer size for {agent}: {len(self.pending_insights[agent])}/{hop}")

        if len(self.pending_insights[agent]) >= hop:
            print(f"\n🚀🚀 [{agent}] TRIGGER EVOLUTION 🚀🚀")
            self.conclude_insight(
                insights=self.pending_insights[agent],
                agent=agent,
                hop=hop,
                **kwargs
            )
            # 3. 清理缓冲区
            conn = sqlite3.connect(self.sqlite_path)
            cursor = conn.cursor()
            cursor.execute("DELETE FROM pending_buffer WHERE role = ?", (agent,))
            conn.commit()
            conn.close()
            self.pending_insights[agent] = []
            print(f"🧹 Clearing buffer for {agent}\n")

    def conclude_insight(self, insights: list[str], agent: str, description: str, prompt: str,
                         max_chars_prompt: int, max_chars_des: int, hop: int) -> str:

        print("\n" + "#" * 80)
        print(f"🔵 [CONCLUDE INSIGHT] Agent: {agent}")

        recent = insights[-hop:]
        current_insight = gpt_chat(
            GMemoryPrompt.conclude_insight_system_prompt,
            GMemoryPrompt.conclude_insight_user_prompt.format(insights="\n".join(recent))
        )

        prev_insight = self.agent_reflection_buffer.get(agent)
        if prev_insight:
            merged_insight = gpt_chat(
                GMemoryPrompt.conclude_insight_system_prompt,
                GMemoryPrompt.conclude_insight_user_prompt.format(insights=f"{prev_insight}\n{current_insight}")
            )
        else:
            merged_insight = current_insight

        # 4. 存入总结见解向量库 (独立存放)
        self.summary_insight_db.add_texts(
            texts=[merged_insight],
            metadatas=[{"agent": agent, "type": "summary", "timestamp": "latest"}]
        )

        decision = self.justify_insight(merged_insight, agent, description, prompt, max_chars_prompt, max_chars_des)

        # 更新反射缓存到 SQLite
        conn = sqlite3.connect(self.sqlite_path)
        cursor = conn.cursor()
        new_val = merged_insight if decision == "EDIT" else None
        cursor.execute("INSERT OR REPLACE INTO reflection_buffer (role, content) VALUES (?, ?)", (agent, new_val))
        conn.commit()
        conn.close()
        self.agent_reflection_buffer[agent] = new_val

        return merged_insight

    def justify_insight(self, insight, role, description, prompt, max_chars_prompt, max_chars_des):
        print("\n⚖️ [JUDGE STEP]")
        result = gpt_chat(
            GMemoryPrompt.judge_system_prompt,
            GMemoryPrompt.judge_user_prompt.format(role_description=description, agent_prompt=prompt, insight=insight)
        )
        decision = self._parse_rule(result)
        print(f"🎯 Parsed decision: {decision}")

        if decision == "ADD":
            print("➕ Updating prompt & description in SQLite...")
            new_prompt = self._safe_merger(prompt, insight, max_chars_prompt)
            new_description = self._safe_merger(description, insight, max_chars_des)

            conn = sqlite3.connect(self.sqlite_path)
            cursor = conn.cursor()
            cursor.execute("UPDATE agents SET prompt = ?, description = ? WHERE role = ?",
                           (new_prompt, new_description, role))
            conn.commit()
            conn.close()

            self.prompt_cache[role] = new_prompt
            self.description_cache[role] = new_description

        return decision

    def _parse_rule(self, rule: str) -> str:
        match = re.search(r"Decision:\s*(REMOVE|EDIT|ADD)", rule, re.IGNORECASE)
        return match.group(1).upper() if match else ("ADD" if "ADD" in rule.upper() else "REMOVE")

    def _safe_merger(self, original_text: str, insight: str, max_chars: int) -> str:
        return gpt_chat(GMemoryPrompt.merge_system_prompt,
                        GMemoryPrompt.merge_user_prompt.format(original_text=original_text, insight=insight,
                                                               max_chars=max_chars))

    def get_latest_agent_status(self, agent_role: str):
        """从数据库获取指定 Agent 最新的 Prompt 和 Description"""
        conn = sqlite3.connect(self.sqlite_path)
        cursor = conn.cursor()

        cursor.execute("SELECT prompt, description FROM agents WHERE role = ?", (agent_role,))
        result = cursor.fetchone()
        conn.close()

        if result:
            return {
                "role": agent_role,
                "prompt": result[0],
                "description": result[1]
            }
        else:
            return f"❌ 未找到角色: {agent_role}"

    def print_all_agents_status(self):
        """打印所有 Agent 的最新状态"""
        conn = sqlite3.connect(self.sqlite_path)
        cursor = conn.cursor()
        cursor.execute("SELECT role, prompt, description FROM agents")
        rows = cursor.fetchall()
        conn.close()

        print("\n" + "=" * 30 + " 📢 最新 Agent 状态一览 " + "=" * 30)
        for role, prompt, description in rows:
            print(f"\n👤 角色: {role}")
            print(f"📝 Description: {description}")
            print(f"📜 Prompt: {prompt[:200]}..." if len(prompt) > 200 else f"📜 Prompt: {prompt}")
            print("-" * 80)

# =========================
# 🔹 测试流水线 (保持一致)
# =========================
def test_multi_agent_pipeline():
    # 实例化，现在所有路径都封装在类内部
    ig = InsightGraph()

    tool = MMLUPromptSet()
    all_agents = ['Mathematician', 'Biologist', 'Ethicist', 'Doctor']
    tasks = ["AI对就业的影响", "基因编辑的伦理", "全球化倒退的冲击"]

    for task in tasks:
        print("\n" + "=" * 100)
        print(f"🚀 NEW TASK: {task}")
        print("=" * 100)

        selected_agents = random.sample(all_agents, random.randint(2, 3))
        for agent in selected_agents:
            ans = ig.get_answer(agent, ig.get_role_prompt(agent), task)
            ins = ig.get_agent_insight(ig.get_role_des(agent), ig.get_role_prompt(agent), task, ans)

            ig.add_and_check_insight(
                agent=agent,
                task=task,
                insight_item=ins,
                hop=2,
                description=ig.get_role_des(agent),
                prompt=ig.get_role_prompt(agent),
                max_chars_prompt=len(tool.get_description(agent)),
                max_chars_des=len(tool.get_role_des(agent))
            )
            result = ig.get_latest_agent_status(agent)
            print(result)


if __name__ == "__main__":
    test_multi_agent_pipeline()