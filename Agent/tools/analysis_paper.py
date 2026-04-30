# Agent/tools/analysis_tools.py

import os
import json
from pathlib import Path
from langchain.tools import tool

@tool(description="读取论文目录结构")
def inspect_paper_structure(source_path: str) -> str:
    """
    查看指定论文目录下包含哪些文件，用于定位论文正文内容。
    输入:
        source_path: 论文目录路径
    输出:
        文件列表
    """
    path = Path(source_path)

    if not path.exists():
        return f"路径不存在: {source_path}"

    files = []
    for root, dirs, filenames in os.walk(path):
        for f in filenames:
            rel_path = os.path.relpath(os.path.join(root, f), source_path)
            files.append(rel_path)

    return json.dumps(files, ensure_ascii=False, indent=2)

@tool(description="读取论文正文")
def read_paper_content(source_path: str) -> str:
  """
  读取指定路径的文件内容。
  """
  try:
    with open(file_path, 'r', encoding='utf-8') as f:
      return f.read()
  except FileNotFoundError:
    str = f"错误：文件未找到 at path: {file_path}"
    return str
  except Exception as e:
    str = f"读取文件时发生错误: {e}"
    return str

@tool(description="读取源码核心模块（辅助方法分析）")
def read_code_files(source_path: str) -> str:
    """
    读取论文项目中的核心代码文件，用于分析算法实现。
    默认读取:
    train.py / model.py / main.py / agent.py
    """
    path = Path(source_path)

    if not path.exists():
        return f"路径不存在: {source_path}"

    target_files = ["train.py", "model.py", "main.py", "agent.py"]

    collected = []

    for root, dirs, files in os.walk(path):
        for file in files:
            if file in target_files:
                full_path = Path(root) / file
                try:
                    with open(full_path, "r", encoding="utf-8") as f:
                        content = f.read()[:15000]
                        collected.append(
                            f"\n===== {full_path.name} =====\n{content}"
                        )
                except:
                    continue

    if not collected:
        return "未找到核心代码文件"

    return "\n".join(collected)

@tool(description="综合读取单篇论文")
def analyze_single_paper(paper: dict) -> str:
    """
    输入单篇论文metadata：
    {
        title,
        source,
        year,
        citations
    }

    输出：
    论文完整内容 + 核心代码摘要
    """
    source_path = paper.get("source", "")

    structure = inspect_paper_structure.invoke(source_path)
    content = read_paper_content.invoke(source_path)
    code = read_code_files.invoke(source_path)

    result = {
        "title": paper.get("title", ""),
        "year": paper.get("year", ""),
        "citations": paper.get("citations", ""),
        "structure": structure,
        "paper_content": content,
        "code_content": code
    }

    return json.dumps(result, ensure_ascii=False, indent=2)