# ============================================
# 向量存储与检索模块
# 基于 ChromaDB + sentence-transformers 的本地RAG方案
# ============================================

import os
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from config import Config
from document_loader import DocumentChunk

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """检索结果数据结构"""
    chunk: DocumentChunk
    score: float
    rank: int


class BaseEmbedding:
    """Embedding 基类，定义统一接口"""

    def embed_query(self, text: str) -> List[float]:
        raise NotImplementedError

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError


class MockEmbedding(BaseEmbedding):
    """
    Mock Embedding（用于测试/演示）

    使用简单的词频哈希生成固定维度的向量，
    不依赖任何外部模型，速度极快。
    注意：语义相似度不准确，仅用于测试流程。
    """

    def __init__(self, dimension: int = 128):
        self.dimension = dimension
        logger.info(f"使用 MockEmbedding (维度={dimension})，仅用于测试")

    def _text_to_vector(self, text: str) -> List[float]:
        """简单的文本到向量映射（基于字符哈希）"""
        vector = [0.0] * self.dimension
        text = text.lower()
        for i, char in enumerate(text):
            hash_val = hash(char + str(i % 7))
            idx = abs(hash_val) % self.dimension
            vector[idx] += 1.0
        # 归一化
        norm = sum(x * x for x in vector) ** 0.5
        if norm > 0:
            vector = [x / norm for x in vector]
        return vector

    def embed_query(self, text: str) -> List[float]:
        return self._text_to_vector(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._text_to_vector(t) for t in texts]


class LocalEmbedding(BaseEmbedding):
    """
    本地Embedding生成器

    使用 sentence-transformers 在本地生成Embedding，
    完全离线，无需调用API。
    """

    def __init__(self, model_name: str = None):
        self.model_name = model_name or Config.LOCAL_EMBEDDING_MODEL
        self._model = None
        logger.info(f"本地Embedding模型: {self.model_name}")

    def _load_model(self):
        """懒加载模型"""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                logger.info(f"正在加载Embedding模型: {self.model_name}...")
                self._model = SentenceTransformer(self.model_name)
                logger.info("Embedding模型加载完成")
            except ImportError:
                raise ImportError(
                    "请安装 sentence-transformers: pip install sentence-transformers"
                )
        return self._model

    def embed_query(self, text: str) -> List[float]:
        """生成单个查询的Embedding"""
        model = self._load_model()
        embedding = model.encode(text, show_progress_bar=False)
        return embedding.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量生成文档Embedding"""
        model = self._load_model()
        embeddings = model.encode(texts, show_progress_bar=False, batch_size=32)
        return embeddings.tolist()


class VectorStore:
    """
    向量存储与检索器

    基于 ChromaDB 的本地向量数据库，支持：
    - 文档块的向量化存储
    - 相似度检索
    - 持久化存储
    - 增量更新

    设计说明：手动管理Embedding计算，避免ChromaDB不同版本
    的embedding_function接口兼容问题。
    """

    def __init__(
        self,
        persist_directory: str = None,
        collection_name: str = None,
        embedding_mode: str = None,
        top_k: int = None,
        similarity_threshold: float = None,
        embedding: BaseEmbedding = None
    ):
        self.persist_directory = persist_directory or Config.VECTOR_DB_PATH
        self.collection_name = collection_name or Config.VECTOR_COLLECTION_NAME
        self.embedding_mode = embedding_mode or Config.EMBEDDING_MODE
        self.top_k = top_k or Config.TOP_K
        self.similarity_threshold = similarity_threshold or Config.SIMILARITY_THRESHOLD

        self._client = None
        self._collection = None
        self._embedding = embedding  # 支持注入自定义Embedding实例

        self._init_vector_store()
        logger.info(f"向量存储初始化完成 (路径: {self.persist_directory})")

    def _init_vector_store(self):
        """初始化向量数据库"""
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError:
            raise ImportError("请安装 chromadb: pip install chromadb")

        # 创建持久化目录
        os.makedirs(self.persist_directory, exist_ok=True)

        # 初始化ChromaDB客户端（持久化模式）
        self._client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )

        # 初始化Embedding生成器（如果没有注入的话）
        if self._embedding is None:
            if self.embedding_mode == "local":
                try:
                    self._embedding = LocalEmbedding()
                except Exception as e:
                    logger.warning(f"本地Embedding初始化失败: {e}，自动降级为Mock模式")
                    self._embedding = MockEmbedding()
                    self.embedding_mode = "mock"
            elif self.embedding_mode == "mock":
                self._embedding = MockEmbedding()
            else:
                logger.warning(f"未知的Embedding模式: {self.embedding_mode}，使用Mock模式")
                self._embedding = MockEmbedding()
                self.embedding_mode = "mock"

        # 获取或创建集合（不使用embedding_function，手动管理）
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def close(self):
        """关闭向量数据库连接（释放文件锁）"""
        if self._client is not None:
            # ChromaDB 1.x 没有显式的close方法，但删除引用可以帮助GC
            self._collection = None
            self._client = None
            logger.info("向量数据库连接已关闭")

    def add_chunks(self, chunks: List[DocumentChunk]):
        """
        批量添加文档块到向量库

        参数：
            chunks: DocumentChunk 列表
        """
        if not chunks:
            logger.warning("没有文档块需要添加")
            return

        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        # 检查是否已存在，避免重复
        existing_ids = set()
        try:
            existing = self._collection.get(ids=ids, include=[])
            existing_ids = set(existing["ids"])
        except Exception:
            pass

        # 过滤掉已存在的
        new_chunks = [c for c in chunks if c.chunk_id not in existing_ids]
        if not new_chunks:
            logger.info(f"所有 {len(chunks)} 个文档块已存在，跳过添加")
            return

        ids = [chunk.chunk_id for chunk in new_chunks]
        documents = [chunk.content for chunk in new_chunks]
        # ChromaDB 1.x 不允许空 metadata，确保每个都有内容
        metadatas = []
        for chunk in new_chunks:
            meta = dict(chunk.metadata) if chunk.metadata else {}
            if not meta:
                meta["_placeholder"] = "true"
            metadatas.append(meta)

        # 手动计算Embedding
        embeddings = self._embedding.embed_documents(documents)

        self._collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings
        )

        logger.info(f"已添加 {len(new_chunks)} 个文档块到向量库")

    def add_document(self, content: str, document_name: str):
        """
        便捷方法：添加单个文档（自动分块）

        参数：
            content: 文档内容
            document_name: 文档名称
        """
        from document_loader import DocumentLoader
        loader = DocumentLoader()
        chunks = loader.split_text(content, document_name)
        self.add_chunks(chunks)

    def add_file(self, file_path: str):
        """
        便捷方法：添加单个文件

        参数：
            file_path: 文件路径
        """
        from document_loader import DocumentLoader
        loader = DocumentLoader()
        chunks = loader.load_and_split(file_path)
        self.add_chunks(chunks)

    def add_directory(self, dir_path: str):
        """
        便捷方法：批量添加目录下所有文档

        参数：
            dir_path: 目录路径
        """
        from document_loader import DocumentLoader
        loader = DocumentLoader()
        docs = loader.load_directory(dir_path)

        all_chunks = []
        for name, content in docs.items():
            chunks = loader.split_text(content, name)
            all_chunks.extend(chunks)

        self.add_chunks(all_chunks)
        logger.info(f"从 {dir_path} 添加了 {len(all_chunks)} 个文档块")

    def search(
        self,
        query: str,
        top_k: int = None,
        threshold: float = None,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        相似度检索

        参数：
            query: 查询文本
            top_k: 返回结果数量
            threshold: 相似度阈值（0-1，越大越严格）
            filter_metadata: 元数据过滤条件

        返回：
            SearchResult 列表，按相似度从高到低排序
        """
        top_k = top_k or self.top_k
        threshold = threshold or self.similarity_threshold

        # 手动计算查询Embedding
        query_embedding = self._embedding.embed_query(query)

        # ChromaDB的距离是余弦距离，范围[0, 2]，0表示最相似
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k * 2, self.count()),
            where=filter_metadata
        )

        search_results = []
        if not results["ids"] or not results["ids"][0]:
            return search_results

        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0] if results.get("distances") else [0] * len(ids)

        rank = 0
        for i, doc_id in enumerate(ids):
            # 余弦距离转相似度分数: score = 1 - distance/2
            distance = distances[i] if i < len(distances) else 0
            score = 1.0 - (distance / 2.0)

            if score < threshold:
                continue

            rank += 1
            chunk = DocumentChunk(
                chunk_id=doc_id,
                content=documents[i],
                document_name=metadatas[i].get("source", "unknown") if metadatas[i] else "unknown",
                chunk_index=metadatas[i].get("chunk_index", 0) if metadatas[i] else 0,
                metadata=metadatas[i] or {}
            )

            search_results.append(SearchResult(
                chunk=chunk,
                score=score,
                rank=rank
            ))

            if rank >= top_k:
                break

        logger.info(f"检索 '{query[:30]}...' 返回 {len(search_results)} 个结果")
        return search_results

    def search_with_context(self, query: str, top_k: int = None) -> str:
        """
        检索并拼接为上下文文本（用于RAG增强）

        参数：
            query: 查询文本
            top_k: 返回结果数量

        返回：
            拼接后的上下文字符串
        """
        results = self.search(query, top_k=top_k)
        if not results:
            return ""

        context_parts = []
        for i, result in enumerate(results, 1):
            source = result.chunk.document_name
            content = result.chunk.content
            context_parts.append(f"【文档{i}: {source}】\n{content}")

        context = "\n\n".join(context_parts)
        return context

    def delete_by_document(self, document_name: str):
        """
        根据文档名称删除所有相关块

        参数：
            document_name: 文档名称
        """
        self._collection.delete(
            where={"source": document_name}
        )
        logger.info(f"已删除文档 {document_name} 的所有向量")

    def clear(self):
        """清空整个向量集合"""
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = self._client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info("向量库已清空")

    def count(self) -> int:
        """获取向量库中的块数量"""
        try:
            return self._collection.count()
        except Exception:
            return 0

    def list_documents(self) -> List[str]:
        """列出向量库中所有文档名称"""
        try:
            results = self._collection.get(include=["metadatas"])
            if not results["metadatas"]:
                return []

            sources = set()
            for meta in results["metadatas"]:
                if meta and "source" in meta:
                    sources.add(meta["source"])

            return sorted(list(sources))
        except Exception:
            return []
