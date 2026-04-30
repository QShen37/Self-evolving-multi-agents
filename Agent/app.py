"""
Multi-Agent Research Assistant + Knowledge Base Upload UI
========================================================
功能：
1. 上传TXT文件更新知识库
2. 显示已上传知识库文件列表
3. 用户输入研究问题
4. Planner → Retrieval → Analysis → Conclude 多智能体执行
5. 实时显示Agent执行状态
6. 美观暗色UI界面
"""

import time
import json
import re
import streamlit as st
from pathlib import Path
import sys
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))
from RAG.knowledge_store import KnowledgeBaseService
from PlanningExecuteDAG import PlanningExecuteDAG
from ResearchAgent import ResearchAgent as RAgent


# =========================
# 页面配置
# =========================
st.set_page_config(
    page_title="Multi-Agent Research System",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================
# 自定义CSS美化
# =========================
st.markdown("""
<style>
:root {
    --bg-main: #f5f8fc;
    --bg-panel: #ffffff;
    --bg-soft: #eef4fb;
    --border: #d5e0ee;
    --text-main: #1f2a37;
    --text-sub: #53657a;
    --accent: #1e8fff;
    --accent-strong: #0f76df;
    --accent-soft: rgba(30, 143, 255, 0.12);
    --shadow: 0 8px 24px rgba(13, 36, 67, 0.08);
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(circle at 8% -10%, rgba(30, 143, 255, 0.16), transparent 36%),
        radial-gradient(circle at 95% -2%, rgba(76, 162, 255, 0.14), transparent 34%),
        var(--bg-main);
    color: var(--text-main);
}

.main {
    color: var(--text-main);
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #f8fbff 0%, #eff5fc 100%);
    border-right: 1px solid var(--border);
}

section[data-testid="stSidebar"] * {
    color: var(--text-main) !important;
}

.block-container {
    padding-top: 2.2rem !important;
    padding-bottom: 2rem !important;
    max-width: 1150px;
}

.hero-box {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.98), #f1f7ff 60%, #e9f3ff 100%);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 22px 24px;
    margin-bottom: 14px;
    box-shadow: var(--shadow);
}

.hero-title {
    color: var(--text-main);
    font-size: 30px;
    font-weight: 700;
    letter-spacing: 0.2px;
    margin-bottom: 8px;
}

.hero-subtitle {
    color: var(--text-sub);
    font-size: 15px;
    line-height: 1.7;
}

.stTextArea textarea {
    background-color: var(--bg-panel) !important;
    color: var(--text-main) !important;
    border-radius: 14px !important;
    border: 1px solid var(--border) !important;
    padding: 12px 14px !important;
}

.stTextArea textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 0.2rem var(--accent-soft) !important;
}

.stButton button {
    background: linear-gradient(90deg, var(--accent), var(--accent-strong));
    color: #ffffff;
    font-weight: 700;
    border-radius: 12px;
    border: 0;
    height: 3em;
    width: 100%;
    transition: transform 0.18s ease, box-shadow 0.18s ease, filter 0.18s ease;
}

.stButton button:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 18px rgba(15, 118, 223, 0.25);
    filter: brightness(1.03);
}

.stFileUploader {
    background-color: var(--bg-panel);
    padding: 14px;
    border-radius: 14px;
    border: 1px solid var(--border);
}

.agent-box {
    background: linear-gradient(180deg, #ffffff, #f6faff);
    padding: 16px;
    border-radius: 14px;
    border: 1px solid var(--border);
    color: #253547;
    font-family: Consolas, "Courier New", monospace;
    white-space: pre-wrap;
    line-height: 1.65;
}

.result-box {
    background: linear-gradient(160deg, #ffffff 0%, #f4f9ff 100%);
    padding: 30px;
    border-radius: 18px;
    color: var(--text-main);
    font-size: 17px;
    line-height: 1.9;
    border: 1px solid var(--border);
    box-shadow: var(--shadow);
}

.result-title {
    color: var(--accent);
    font-size: 22px;
    font-weight: 700;
    margin-bottom: 18px;
}

.uploaded-file-box {
    background: var(--bg-panel);
    padding: 12px;
    border-radius: 12px;
    border: 1px solid var(--border);
    margin-bottom: 10px;
    font-size: 14px;
    line-height: 1.6;
}

[data-testid="stExpander"] {
    border-radius: 12px;
    border: 1px solid var(--border);
    background-color: var(--bg-panel);
}

h1, h2, h3, h4, h5, h6, p, label, span, li, div {
    color: var(--text-main);
}

[data-testid="stCaptionContainer"] {
    color: var(--text-sub) !important;
}
</style>
""", unsafe_allow_html=True)


# =========================
# 初始化知识库服务
# =========================
if "service" not in st.session_state:
    st.session_state["service"] = KnowledgeBaseService()


# =========================
# Sidebar 上传知识库
# =========================
with st.sidebar:
    st.header("📚 知识库上传")

    # 防止重复上传触发
    if "last_uploaded_file" not in st.session_state:
        st.session_state["last_uploaded_file"] = None

    uploader_file = st.file_uploader(
        "上传TXT文件",
        type=["txt"],
        accept_multiple_files=False
    )

    if uploader_file is not None:
        file_name = uploader_file.name
        file_type = uploader_file.type
        file_size = uploader_file.size / 1024

        st.write(f"**文件名：** {file_name}")
        st.write(f"**格式：** {file_type}")
        st.write(f"**大小：** {file_size:.2f} KB")

        # 只有新文件才执行上传
        if st.session_state["last_uploaded_file"] != file_name:

            text = uploader_file.getvalue().decode("utf-8")

            with st.spinner("载入知识库中..."):
                time.sleep(1)

                result = st.session_state["service"].upload_by_str(
                    text,
                    file_name
                )

            st.success("知识库更新完成")
            st.write(result)

            # 记录当前已上传文件
            st.session_state["last_uploaded_file"] = file_name

            # 只刷新一次
            st.rerun()

    # =========================
    # 已上传文件列表（永久读取）
    # =========================
    st.markdown("---")
    st.subheader("📂 已上传文本")

    uploaded_files = st.session_state["service"].get_uploaded_files()

    if uploaded_files:
        st.caption(f"共上传 {len(uploaded_files)} 个文件")

        # 最新文件优先显示
        uploaded_files = list(reversed(uploaded_files))

        for idx, file in enumerate(uploaded_files, 1):
            st.markdown(
                f"""
                <div class="uploaded-file-box">
                    <b>{idx}. {file['name']}</b><br>
                    📦 {file['size_kb']} KB<br>
                    🧩 Chunk数: {file.get('chunk_count', '未知')}<br>
                    🕒 {file['upload_time']}
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        st.info("暂无上传文件")

    # =========================
    # 文件统计信息
    # =========================
    st.markdown("---")
    st.subheader("📊 知识库统计")

    total_files = st.session_state["service"].get_uploaded_files_count()

    st.metric(
        label="已上传文件总数",
        value=total_files
    )


# =========================
# 主界面
# =========================
st.markdown("""
<div class="hero-box">
    <div class="hero-title">🧠 Multi-Agent Research Assistant</div>
    <div class="hero-subtitle">
        智能论文检索 · 多智能体分析 · 自动研究总结<br>
        Planner → Retrieval → Analysis → Conclude 全流程协同研究
    </div>
</div>
""", unsafe_allow_html=True)

query = st.text_area(
    "请输入你的研究问题",
    height=150,
    placeholder="例如：帮我搜索2025年后的多智能体研究论文，并分析其核心创新点。"
)

run_btn = st.button("🚀 开始研究")


# =========================
# 状态区
# =========================
status_box = st.empty()
log_box = st.empty()


# =========================
# Pipeline
# =========================
def run_pipeline(dag, query):
    logs = []

    def callback(event, data):
        if event == "node_start":
            logs.append(f"🚀 开始执行: {data}")
            status_box.info(f"当前Agent: {data}")

        elif event == "node_input":
            logs.append(f"📥 输入: {data}")

        elif event == "node_end":
            logs.append(f"📤 完成: {data['node']}")

        elif event == "done":
            logs.append("✅ 全部完成")

        log_box.markdown(
            f'<div class="agent-box">{"".join([log + chr(10) for log in logs])}</div>',
            unsafe_allow_html=True
        )

    dag.set_callbacks(callback)

    result = dag.run(query)

    return result

def build():
    dag = PlanningExecuteDAG()

    # 任务规划
    dag.add_node("planner", RAgent.planner_agent)

    # 本地知识库RAG检索
    dag.add_node("rag", RAgent.RAGAgent, ["planner"])

    # 外部论文检索
    # dag.add_node("retrieval", RAgent.retrieval_agent, ["planner"])
    #
    # # 深度分析
    # dag.add_node("analysis", RAgent.analysis_agent, ["retrieval"])
    #
    # # 综合总结
    # dag.add_node("conclude", RAgent.conclude_agent, [ "rag"])

    return dag

# =========================
# 执行
# =========================

if run_btn and query:

    dag = build()

    with st.spinner("🤖 多智能体系统正在推理中..."):
        result = run_pipeline(dag, query)

    st.success("执行完成 🎉")

    # =========================
    # 最终结果展示
    # =========================
    # 最终输出（HTML渲染）
    st.markdown("## 📌 最终结论")

    st.markdown(
        f"""
        <div style="
            background:#ffffff;
            padding:20px;
            border-radius:12px;
            color:#000000;
            font-size:16px;
            line-height:1.8;
            box-shadow:0 4px 12px rgba(0,0,0,0.08);
            border:1px solid #e0e0e0;
            white-space:pre-wrap;
        ">
        {result.get("rag", "无结果")['rag_result']}
        </div>
        """,
        unsafe_allow_html=True
    )

    # =========================
    # Trace
    # =========================
    with st.expander("🔍 查看完整执行过程 Trace"):
        st.json(result["trace"])