#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG 模块演示脚本
验证本地向量库、文档加载、语义检索功能
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from vector_store import VectorStore, MockEmbedding
from document_loader import DocumentLoader


def main():
    print("=" * 60)
    print("  RAG 模块功能演示（Mock Embedding 模式）")
    print("=" * 60)

    # 初始化组件
    print("\n[1/4] 初始化组件...")
    embedding = MockEmbedding(dimension=128)
    vs = VectorStore(
        persist_directory="./data/vector_db_demo",
        collection_name="demo_docs",
        embedding=embedding
    )
    loader = DocumentLoader(chunk_size=300, chunk_overlap=30)
    print("  ✓ 向量存储初始化完成")
    print("  ✓ 文档加载器初始化完成")

    # 清空旧数据
    vs.clear()

    # 加载文档
    print("\n[2/4] 加载并分块文档...")
    files = [
        "./data/documents/合同模板.txt",
        "./data/documents/会议纪要.txt"
    ]
    total_chunks = 0
    for f in files:
        if os.path.exists(f):
            chunks = loader.load_and_split(f)
            vs.add_chunks(chunks)
            total_chunks += len(chunks)
            print(f"  ✓ {os.path.basename(f)}: {len(chunks)} 个块")

    print(f"\n  向量库统计:")
    print(f"    总块数: {vs.count()}")
    print(f"    文档数: {len(vs.list_documents())}")
    print(f"    文档列表: {', '.join(vs.list_documents())}")

    # 语义检索测试
    print("\n[3/4] 语义检索测试...")
    queries = [
        "合同有效期是多久？",
        "会议有哪些人参加？",
        "项目预算是多少？"
    ]

    for q in queries:
        print(f"\n  查询: \"{q}\"")
        results = vs.search(q, top_k=2, threshold=0.1)
        if results:
            for r in results:
                preview = r.chunk.content[:50].replace("\n", " ")
                print(f"    [{r.rank}] {r.chunk.document_name} | 相似度: {r.score:.3f}")
                print(f"         内容预览: {preview}...")
        else:
            print(f"    无结果")

    # 测试上下文拼接
    print("\n[4/4] RAG上下文拼接测试...")
    context = vs.search_with_context("合同甲方是谁？", top_k=2)
    print(f"  拼接后的上下文长度: {len(context)} 字符")
    if context:
        print(f"  内容预览:")
        lines = context.split("\n")[:6]
        for line in lines:
            print(f"    {line}")

    print("\n" + "=" * 60)
    print("  ✅ RAG 模块运行成功！")
    print("=" * 60)
    print("\n说明:")
    print("  - 当前使用 MockEmbedding（哈希向量），仅用于流程验证")
    print("  - 实际使用请安装 sentence-transformers 并配置真实 Embedding 模型")
    print("  - 真实模型下语义检索效果会更准确")

    vs.close()


if __name__ == "__main__":
    main()
