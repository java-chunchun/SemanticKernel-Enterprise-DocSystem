# ============================================
# 文档处理器单元测试
# ============================================

import sys
import os
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest


class TestDocumentLoader:
    """测试文档加载器"""

    @pytest.fixture
    def loader(self):
        from document_loader import DocumentLoader
        return DocumentLoader(chunk_size=200, chunk_overlap=20)

    def test_load_txt_document(self, loader):
        """测试加载txt文档"""
        content = loader.load_document("./data/documents/合同模板.txt")
        assert len(content) > 0
        assert isinstance(content, str)

    def test_split_text_basic(self, loader):
        """测试基本文本分块"""
        text = "这是第一段。\n\n这是第二段。\n\n这是第三段。"
        chunks = loader.split_text(text, "test.txt")
        assert len(chunks) > 0
        assert all(c.content.strip() for c in chunks)

    def test_split_text_long(self, loader):
        """测试长文本分块"""
        text = "测试内容。" * 100  # 约500字
        chunks = loader.split_text(text, "long.txt")
        assert len(chunks) >= 2
        for chunk in chunks:
            assert len(chunk.content) <= 250  # chunk_size + overlap 左右

    def test_split_chunk_metadata(self, loader):
        """测试分块元数据"""
        text = "第一段。\n\n第二段。\n\n第三段。"
        chunks = loader.split_text(text, "meta_test.txt")
        assert chunks[0].document_name == "meta_test.txt"
        assert chunks[0].chunk_index == 0
        assert "source" in chunks[0].metadata

    def test_load_and_split(self, loader):
        """测试加载并分块"""
        chunks = loader.load_and_split("./data/documents/会议纪要.txt")
        assert len(chunks) > 0
        assert chunks[0].document_name == "会议纪要.txt"

    def test_load_directory(self, loader):
        """测试批量加载目录"""
        docs = loader.load_directory("./data/documents")
        assert len(docs) >= 2
        assert "合同模板.txt" in docs
        assert "会议纪要.txt" in docs


class TestVectorStore:
    """测试向量存储（使用临时目录避免污染生产数据）"""

    @pytest.fixture
    def temp_db_path(self, tmp_path):
        """创建临时数据库目录（使用pytest内置tmp_path，避免Windows文件锁问题）"""
        return str(tmp_path / "test_vector_db")

    @pytest.fixture
    def vector_store(self, temp_db_path):
        """创建测试用向量存储（使用MockEmbedding，不依赖外部模型）"""
        from vector_store import VectorStore, MockEmbedding
        store = VectorStore(
            persist_directory=temp_db_path,
            collection_name="test_collection",
            top_k=2,
            embedding=MockEmbedding(dimension=64)
        )
        yield store
        # 先关闭连接释放文件锁，再由tmp_path自动清理
        store.close()

    def test_add_and_search(self, vector_store):
        """测试添加和检索"""
        from document_loader import DocumentChunk

        chunks = [
            DocumentChunk(
                chunk_id="test_1",
                content="Python是一种高级编程语言，广泛用于人工智能和数据分析。",
                document_name="python_intro.txt",
                chunk_index=0
            ),
            DocumentChunk(
                chunk_id="test_2",
                content="机器学习是人工智能的一个分支，让计算机从数据中学习。",
                document_name="ml_intro.txt",
                chunk_index=0
            ),
            DocumentChunk(
                chunk_id="test_3",
                content="篮球是一项团队运动，每队有五名球员上场比赛。",
                document_name="sports.txt",
                chunk_index=0
            )
        ]

        vector_store.add_chunks(chunks)
        assert vector_store.count() == 3

        # 检索与编程相关的内容
        results = vector_store.search("Python编程语言", top_k=2)
        assert len(results) > 0
        assert results[0].score > 0  # 应该有相似度分数

    def test_add_document_method(self, vector_store):
        """测试便捷添加方法"""
        vector_store.add_document(
            "这是一段测试文档内容，用于验证向量存储功能。",
            "test_doc.txt"
        )
        assert vector_store.count() > 0

    def test_list_documents(self, vector_store):
        """测试列出文档"""
        vector_store.add_document("文档一的内容", "doc1.txt")
        vector_store.add_document("文档二的内容", "doc2.txt")

        docs = vector_store.list_documents()
        assert "doc1.txt" in docs
        assert "doc2.txt" in docs

    def test_delete_by_document(self, vector_store):
        """测试按文档删除"""
        vector_store.add_document("文档A内容", "doc_a.txt")
        vector_store.add_document("文档B内容", "doc_b.txt")

        before = vector_store.count()
        vector_store.delete_by_document("doc_a.txt")
        after = vector_store.count()

        assert after < before
        assert "doc_a.txt" not in vector_store.list_documents()

    def test_clear(self, vector_store):
        """测试清空"""
        vector_store.add_document("测试内容", "test.txt")
        assert vector_store.count() > 0

        vector_store.clear()
        assert vector_store.count() == 0


class TestDocumentProcessor:
    """测试文档处理器（基础功能，不依赖API）"""

    @pytest.fixture
    def processor(self):
        sk = pytest.importorskip("semantic_kernel")
        from document_processor import DocumentProcessor
        return DocumentProcessor(use_rag=False)

    def test_load_document(self, processor):
        """测试加载文档"""
        content = processor.load_document("./data/documents/合同模板.txt")
        assert len(content) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
