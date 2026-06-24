# ============================================
# Semantic Kernel 企业文档处理系统配置
# ============================================

import os
from typing import Dict, Any


class Config:
    """系统配置类"""

    # ==========================================
    # LLM 配置
    # ==========================================
    # LLM 提供商：openai / aliyun（阿里云百炼）
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "aliyun")

    # API Key
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-api-key-here")
    ALIYUN_API_KEY = os.getenv("ALIYUN_API_KEY", os.getenv("OPENAI_API_KEY", "your-api-key-here"))

    # API Base URL
    OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    ALIYUN_BASE_URL = os.getenv("ALIYUN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

    # 模型配置
    LLM_MODEL = os.getenv("LLM_MODEL", "qwen-plus")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v3")
    TEMPERATURE = float(os.getenv("TEMPERATURE", "0.1"))

    # ==========================================
    # 本地 Embedding 配置（RAG 使用）
    # ==========================================
    # Embedding 模式：local（本地sentence-transformers）或 openai（云端）
    EMBEDDING_MODE = os.getenv("EMBEDDING_MODE", "local")
    # 本地Embedding模型名称（sentence-transformers）
    LOCAL_EMBEDDING_MODEL = os.getenv("LOCAL_EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
    # Embedding向量维度（paraphrase-multilingual-MiniLM-L12-v2 是 384维）
    EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "384"))

    # ==========================================
    # 向量数据库配置
    # ==========================================
    # 向量数据库路径（本地ChromaDB持久化目录）
    VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", "./data/vector_db")
    # 向量集合名称
    VECTOR_COLLECTION_NAME = os.getenv("VECTOR_COLLECTION_NAME", "documents")

    # ==========================================
    # 文档分块配置
    # ==========================================
    # 分块大小（字符数）
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
    # 分块重叠（字符数）
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

    # ==========================================
    # RAG 检索配置
    # ==========================================
    # 检索返回的块数量
    TOP_K = int(os.getenv("TOP_K", "3"))
    # 相似度阈值
    SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.5"))

    # ==========================================
    # 数据目录
    # ==========================================
    DATA_DIR = os.getenv("DATA_DIR", "./data/documents")
    OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./data/output")

    @classmethod
    def to_dict(cls) -> Dict[str, Any]:
        return {k: v for k, v in cls.__dict__.items()
                if not k.startswith("_") and not callable(v)}
