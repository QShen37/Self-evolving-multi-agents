import os
import json
import config_data as config
import hashlib
from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from datetime import datetime


# =========================
# MD5处理
# =========================
def check_md5(md5_str: str):
    """检查传入的md5字符串是否已经被处理过
    return:
        False -> 未处理
        True  -> 已存在
    """
    if not os.path.exists(config.md5_path):
        open(config.md5_path, 'w', encoding='utf-8').close()
        return False
    else:
        for line in open(config.md5_path, 'r', encoding='utf-8').readlines():
            line = line.strip()
            if line == md5_str:
                return True
        return False


def save_md5(md5_str: str):
    """保存md5记录"""
    with open(config.md5_path, 'a', encoding="utf-8") as f:
        f.write(md5_str + '\n')


def get_string_md5(input_str: str, encoding='utf-8'):
    """字符串转md5"""
    str_bytes = input_str.encode(encoding=encoding)

    md5_obj = hashlib.md5()
    md5_obj.update(str_bytes)

    return md5_obj.hexdigest()


# =========================
# 文件记录存储
# =========================
UPLOAD_RECORD_PATH = os.path.join(config.persist_directory, "uploaded_files.json")


def load_uploaded_files():
    """读取已上传文件记录"""
    if not os.path.exists(UPLOAD_RECORD_PATH):
        return []

    try:
        with open(UPLOAD_RECORD_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except:
        return []


def save_uploaded_file_record(file_record: dict):
    """保存上传文件记录"""
    records = load_uploaded_files()

    # 防重复（按文件名）
    existing_names = [r["name"] for r in records]

    if file_record["name"] not in existing_names:
        records.append(file_record)

        with open(UPLOAD_RECORD_PATH, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)


# =========================
# 知识库服务
# =========================
class KnowledgeBaseService(object):
    def __init__(self):
        os.makedirs(config.persist_directory, exist_ok=True)

        self.chroma = Chroma(
            collection_name=config.collection_name,
            embedding_function=DashScopeEmbeddings(
                model=config.embedding_model_name
            ),
            persist_directory=config.persist_directory,
        )

        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=config.separators,
            length_function=len,
        )

    def upload_by_str(self, data: str, filename):
        """将字符串载入知识库"""
        md5_hex = get_string_md5(data)

        if check_md5(md5_hex):
            return "[跳过]内容已经存在知识库中"

        if len(data) > config.max_split_char_number:
            knowledge_chunks: list[str] = self.spliter.split_text(data)
        else:
            knowledge_chunks = [data]

        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        metadata = {
            "source": filename,
            "create_time": current_time,
            "operator": "ShenQi",
        }

        # 写入向量库
        self.chroma.add_texts(
            knowledge_chunks,
            metadatas=[metadata for _ in knowledge_chunks],
        )

        # 保存MD5
        save_md5(md5_hex)

        # =========================
        # 保存上传记录（永久）
        # =========================
        save_uploaded_file_record({
            "name": filename,
            "size_kb": round(len(data.encode("utf-8")) / 1024, 2),
            "upload_time": current_time,
            "md5": md5_hex,
            "chunk_count": len(knowledge_chunks)
        })

        return f"[成功]内容已经成功载入向量库，共写入 {len(knowledge_chunks)} 个文本块"

    def get_uploaded_files(self):
        """返回所有历史上传文件"""
        return load_uploaded_files()

    def get_uploaded_files_count(self):
        """返回上传文件总数"""
        return len(load_uploaded_files())