#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整演示：阿里云百炼 + 本地RAG（端到端）
"""

import sys
import os
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

# 配置阿里云百炼
os.environ["LLM_PROVIDER"] = "aliyun"
os.environ["ALIYUN_API_KEY"] = os.getenv("ALIYUN_API_KEY", "your-aliyun-api-key-here")
os.environ["LLM_MODEL"] = "qwen-plus"
os.environ["EMBEDDING_MODE"] = "mock"  # 先用Mock，避免下载模型

from src.lightweight_processor import LightweightProcessor
from src.vector_store import VectorStore, MockEmbedding


def print_separator(title=""):
    print()
    print("=" * 70)
    if title:
        print(f"  {title}")
        print("=" * 70)


def main():
    print_separator("Semantic Kernel 企业文档处理系统 - 完整演示")
    print("  LLM: 阿里云百炼 (qwen-plus)")
    print("  RAG: ChromaDB + MockEmbedding")
    print("=" * 70)

    # 初始化处理器
    print("\n⏳ 正在初始化...")
    processor = LightweightProcessor(use_rag=False)  # 先只初始化LLM部分
    print("✅ 处理器初始化完成")

    # ===== 测试1: 文档处理 =====
    print_separator("【演示1】文档完整处理（摘要 + 分类 + 信息提取）")

    test_files = [
        "./data/documents/合同模板.txt",
        "./data/documents/会议纪要.txt"
    ]

    for file_path in test_files:
        if not os.path.exists(file_path):
            continue

        print(f"\n📄 正在处理: {os.path.basename(file_path)}")
        result = processor.process_document(file_path)

        print(f"\n   🏷️  分类: {result['classification']}")
        print(f"   📏 原文长度: {result['content_length']} 字符")
        print(f"\n   📝 摘要:")
        print(f"      {result['summary']}")
        print(f"\n   🔍 关键信息:")
        print(f"      {json.dumps(result['key_info'], ensure_ascii=False, indent=6)}")

    # ===== 测试2: 文档生成 =====
    print_separator("【演示2】文档生成")

    requirements = "生成一份Q4产品规划会议纪要，包含会议时间、参会人员、讨论议题、决议事项四个部分"
    print(f"\n📝 生成要求: {requirements}")
    print(f"\n⏳ 正在生成...")

    document = processor.generate_document(requirements)
    print(f"\n✅ 生成结果 ({len(document)} 字符):")
    print("-" * 60)
    print(document)
    print("-" * 60)

    # ===== 测试3: RAG 知识库构建 =====
    print_separator("【演示3】RAG知识库构建")

    print("\n📚 正在构建知识库...")

    # 用MockEmbedding来加速
    processor.use_rag = True
    processor.vector_store = VectorStore(
        persist_directory="./data/vector_db_demo_full",
        collection_name="demo_full",
        embedding=MockEmbedding(dimension=128)
    )
    processor.document_loader = processor.vector_store  # 复用

    # 添加文档
    data_dir = "./data/documents"
    count = processor.add_directory_to_knowledge_base(data_dir)
    print(f"✅ 已添加 {count} 个文档块到知识库")

    stats = processor.get_knowledge_base_stats()
    print(f"\n📊 知识库统计:")
    print(f"   总块数: {stats['total_chunks']}")
    print(f"   文档数: {len(stats['documents'])}")
    print(f"   文档列表: {', '.join(stats['documents'])}")

    # ===== 测试4: RAG 问答 =====
    print_separator("【演示4】RAG检索增强问答")

    questions = [
        "合同的服务内容包括哪些？",
        "会议的主题是什么？",
        "会议决定了哪些事项？",
        "合同的付款方式是怎样的？"
    ]

    for i, q in enumerate(questions, 1):
        print(f"\n❓ 问题{i}: {q}")
        print(f"   ⏳ 正在检索并生成答案...")
        result = processor.rag_question_answer(q, top_k=2)
        print(f"   💡 答案:")
        # 答案可能有换行，格式化输出
        answer_lines = result['answer'].split('\n')
        for line in answer_lines:
            print(f"      {line}")
        if result['sources']:
            print(f"   📎 参考来源: {', '.join(result['sources'])}")

    # ===== 结束 =====
    print_separator()
    print("  ✅ 所有演示完成！")
    print()
    print("  项目架构说明:")
    print("    - LLM层: 阿里云百炼 (qwen-plus)")
    print("    - 向量库: ChromaDB (本地持久化)")
    print("    - Embedding: Mock (演示用，生产换 sentence-transformers)")
    print("    - 分块策略: 递归字符分块（段落→句子→字符）")
    print("    - 检索算法: 余弦相似度 + HNSW索引")
    print("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏹️  用户中断")
    except Exception as e:
        print(f"\n\n❌ 出错: {e}")
        import traceback
        traceback.print_exc()
