from langchain.tools import tool
import pandas as pd
import os

CSV_PATH = os.path.join(os.path.dirname(__file__), "../../Data/papers.csv")

def load_df():
    return pd.read_csv(CSV_PATH)


@tool
def get_all_papers():
    """从 CSV 加载全部论文。"""
    df = load_df()
    return df.to_dict(orient="records")

@tool
def search_by_name(keyword: str):
    """在论文标题或路径中按关键词搜索。"""

    df = load_df()

    mask = (
        df["Paper"].str.contains(keyword, case=False, na=False) |
        df["Address"].str.contains(keyword, case=False, na=False)
    )

    return df[mask].to_dict(orient="records")

@tool
def filter_by_year_and_cite(min_year: int = None, min_cite: int = None):
    """按年份和引用次数阈值筛选论文。"""

    df = load_df()

    if min_year is not None:
        df = df[df["data"] >= min_year]

    if min_cite is not None:
        df = df[df["cite"] >= min_cite]

    # 按最新 + citation 排序
    df = df.sort_values(by=["data", "cite"], ascending=False)

    return df.to_dict(orient="records")

@tool
def filter_by_state(state: str = "done"):
    """按阅读状态筛选论文（done/todo）。"""

    df = load_df()

    df = df[df["state"] == state]

    return df.to_dict(orient="records")

@tool
def smart_search(keyword: str = "", min_year: int = None, min_cite: int = None, state: str = None):
    """组合条件的智能论文检索。"""

    df = load_df()

    if keyword:
        df = df[
            df["Paper"].str.contains(keyword, case=False, na=False) |
            df["Address"].str.contains(keyword, case=False, na=False)
        ]

    if min_year is not None:
        df = df[df["data"] >= min_year]

    if min_cite is not None:
        df = df[df["cite"] >= min_cite]

    if state:
        df = df[df["state"] == state]

    df = df.sort_values(by=["data", "cite"], ascending=False)

    return df.to_dict(orient="records")

@tool
def search_by_address(path_keyword: str):
    """按目录路径（Address 字段）搜索论文。"""

    df = load_df()

    mask = df["Address"].str.contains(path_keyword, case=False, na=False)

    results = df[mask].to_dict(orient="records")

    # 🔥 可选：读取文件内容
    enriched = []
    base_path = os.path.join(os.path.dirname(__file__), "../../Data")

    for r in results:
        full_path = os.path.join(base_path, r["Address"].lstrip("./"))

        content = None
        try:
            with open(full_path, "r", encoding="utf-8") as f:
                content = f.read()
        except:
            content = "文件未找到"

        r["content"] = content[:1000]
        enriched.append(r)

    return enriched