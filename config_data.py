
md5_path = "Collection/md5.text"


# Chroma
collection_name = "rag"
persist_directory = "Collection/chroma_db"


# spliter
chunk_size = 1000
chunk_overlap = 100
separators = ["\n\n", "\n", ".", "!", "?", "。", "！", "？", " ", ""]
max_split_char_number = 1000        # 文本分割的阈值

chat_history_directory = "Collection/chat_history"

#
similarity_threshold = 1            # 检索返回匹配的文档数量

embedding_model_name = "text-embedding-v4"
chat_model_name = "deepseek-chat"

session_config = {
        "configurable": {
            "session_id": "user_001",
        }
    }
