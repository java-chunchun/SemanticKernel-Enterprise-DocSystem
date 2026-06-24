#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整功能演示：阿里云百炼 + 本地RAG
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

# 设置阿里云API Key
os.environ["ALIYUN_API_KEY"] = os.getenv("ALIYUN_API_KEY", "your-aliyun-api-key-here")
os.environ["LLM_PROVIDER"] = "aliyun"
os.environ["LLM_MODEL"] = "qwen-plus"

from src.document_processor import DocumentProcessor
from src.document_loader import DocumentLoader
from src.vector_store import VectorStore, MockEmbedding


def test_basic_functions(processor):
    """测试基础文档处理功能"""
    print("\n" + "=" * 60)
    print("  【测试1】基础文档处理（摘要/分类/信息提取）")
    print("=" * 60)

    test_file = "./data/documents/合同模板.txt"
    if not os.path.exists(test_file):
        print(f"  ⚠️  测试文件不存在: {test_file}")
        return

    print(f"\n  正在处理: {test_file}")
    result = processor.process_document(test_file)

    print(f"\n  📄 文件名: {result['file_name']}")
    print(f"  📏 内容长度: {result['content_length']} 字符")
    print(f"\n  🏷️  分类结果: {result['classification']}")
    print(f"\n  📝 文档摘要:")
    print(f"     {result['summary']}")
    print(f"\n  🔍 关键信息:")
    import json
    print(f"     {json.dumps(result['key_info'], ensure_ascii=False, indent=4)}")


def test_document_generation(processor):
    """测试文档生成功能"""
    print("\n" + "=" * 60)
    print("  【测试2】文档生成")
    print("=" * 60)

    requirements = "生成一份简短的项目周报模板，包含本周完成、下周计划、风险与问题三个部分"
    print(f"\n  📝 生成要求: {requirements}")
    print(f"\n  ⏳ 正在生成...")

    document = processor.generate_document(requirements)
    print(f"\n  ✅ 生成结果 ({len(document)} 字符):")
    print("-" * 50)
    print(document)
    print("-" * 50)


def test_rag_qa(processor):
    """测试RAG问答功能"""
    print("\n" + "=" * 60)
    print("  【测试3】RAG检索增强问答")
    print("=" * 60)

    if not processor.use_rag:
        print("  ⚠️  RAG功能未启用，跳过测试")
        return

    # 先添加文档到知识库
    print("\n  📚 构建知识库...")
    data_dir = "./data/documents"
    if os.path.isdir(data_dir):
        count = processor.add_directory_to_knowledge_base(data_dir)
        print(f"  ✅ 已添加 {count} 个文档块到知识库")

    stats = processor.get_knowledge_base_stats()
    print(f"  📊 知识库状态: {stats['total_chunks']} 个块, {len(stats['documents'])} 个文档")

    # 测试问答
    questions = [
        "合同的甲方和乙方分别是谁？",
        "会议的主题是什么？",
        "会议决定了哪些事项？"
    ]

    for q in questions:
        print(f"\n  ❓ 问题: {q}")
        print(f"  ⏳ 正在检索并生成答案...")
        result = processor.rag_question_answer(q)
        print(f"  💡 答案:")
        print(f"     {result['answer']}")
        if result['sources']:
            print(f"  📎 参考来源: {', '.join(result['sources'])}")


def main():
    print("=" * 60)
    print("  Semantic Kernel + 阿里云百炼 + 本地RAG 演示")
    print("=" * 60)

    try:
        # 初始化处理器（启用RAG，但用MockEmbedding避免下载模型）
        print("\n  ⏳ 正在初始化...")
        processor = DocumentProcessor(use_rag=False)  # 先只测LLM部分
        print("  ✅ 文档处理器初始化完成")

        # 测试1: 基础文档处理
        test_basic_functions(processor)

        # 测试2: 文档生成
        test_document_generation(processor)

        # 测试3: RAG问答
        print("\n" + "=" * 60)
        print("  初始化RAG组件...")
        print("=" * 60)
        processor_rag = DocumentProcessor(use_rag=True)
        # 用MockEmbedding来加速测试
        from src.vector_store import VectorStore, MockEmbedding
        processor_rag.vector_store = VectorStore(
            persist_directory="./data/vector_db_demo2",
            collection_name="demo_aliyun",
            embedding=MockEmbedding(dimension=128)
        )
        processor_rag.use_rag = True
        test_rag_qa(processor_rag)

        print("\n" + "=" * 60)
        print("  ✅ 所有测试完成！")
        print("=" * 60)

    except Exception as e:
        print(f"\n  ❌ 出错了: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
