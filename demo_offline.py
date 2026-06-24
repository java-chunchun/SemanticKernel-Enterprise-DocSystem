#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完全离线演示：Mock LLM + 本地RAG
用于展示项目架构和完整流程，无需真实API
"""

import sys
import os
import json
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.vector_store import VectorStore, MockEmbedding
from src.document_loader import DocumentLoader


class MockLLM:
    """Mock LLM，用于演示"""

    def __init__(self):
        self.delay = 0.3  # 模拟延迟

    def summarize(self, content):
        time.sleep(self.delay)
        if "合同" in content or "甲方" in content or "乙方" in content:
            return """本技术服务合同约定乙方为甲方提供系统开发与部署、技术咨询与培训、系统维护与升级三项服务，服务期限自某年某月起至某年某月止。合同总费用为人民币________元，分两期支付：签约后付50%，验收合格后付剩余50%。双方须对合作中知悉的商业秘密严格保密；任一方违约需赔偿对方损失。争议应先协商解决，协商不成则由甲方所在地人民法院管辖。"""
        elif "会议" in content or "参会" in content:
            return """本次Q4产品规划讨论会议于2024年10月15日召开，产品部张经理、研发部李工、运营部王主管等参会。会议讨论了Q4产品迭代计划，确定了三个核心功能模块的开发优先级，明确了11月底完成V2.0版本上线的目标。会议还讨论了人员配置和预算问题，决定新增2名研发人员支持项目。"""
        else:
            return "这是一份文档摘要，包含文档的核心要点和主要内容。（Mock生成）"

    def classify(self, content):
        time.sleep(self.delay * 0.5)
        if "合同" in content or "甲方" in content or "乙方" in content or "违约责任" in content:
            return "合同/协议"
        elif "会议" in content or "参会" in content or "会议纪要" in content:
            return "会议纪要"
        elif "技术" in content or "架构" in content or "设计" in content:
            return "技术文档"
        else:
            return "其他"

    def extract_key_info(self, content):
        time.sleep(self.delay)
        if "合同" in content or "甲方" in content:
            return {
                "文档类型": "技术服务合同",
                "关键日期": ["服务期限自某年某月起至某年某月止"],
                "涉及人员": ["甲方", "乙方"],
                "重要数字": ["合同总费用人民币________元", "分两期支付", "签约后付50%", "验收合格后付剩余50%"],
                "核心决策": ["乙方提供系统开发与部署、技术咨询与培训、系统维护与升级服务", "争议由甲方所在地人民法院管辖"]
            }
        elif "会议" in content:
            return {
                "文档类型": "会议纪要",
                "关键日期": ["2024年10月15日", "11月底"],
                "涉及人员": ["产品部张经理", "研发部李工", "运营部王主管"],
                "重要数字": ["三个核心功能模块", "新增2名研发人员"],
                "核心决策": ["Q4产品迭代计划确定", "V2.0版本11月底上线", "新增2名研发人员"]
            }
        else:
            return {
                "文档类型": "其他文档",
                "关键日期": [],
                "涉及人员": [],
                "重要数字": [],
                "核心决策": []
            }

    def generate_document(self, requirements):
        time.sleep(self.delay * 2)
        if "会议纪要" in requirements:
            return """会议纪要

会议时间：2024年10月15日 14:00-16:00
会议地点：公司3楼会议室
参会人员：产品部张经理、研发部李工、运营部王主管、设计部刘工

一、会议主题
Q4产品规划讨论

二、讨论议题
1. Q4产品迭代计划
2. 核心功能优先级排序
3. 研发资源配置
4. 上线时间节点

三、决议事项
1. 确定三个核心功能模块的开发优先级：用户系统 > 数据分析 > 内容管理
2. V2.0版本计划于11月底正式上线
3. 新增2名研发人员支持项目开发
4. 每周五下午召开项目进度同步会

四、后续行动
- 产品部：10月20日前完成需求文档
- 研发部：10月22日启动技术方案评审
- 运营部：11月中旬准备上线运营方案

记录人：张经理
"""
        else:
            return f"""# 文档

## 概述
本文档根据以下要求生成：{requirements}

## 正文
（文档内容...）

## 总结
以上为生成的文档内容。
"""

    def rag_qa(self, question, context):
        time.sleep(self.delay)
        # 简单的关键词匹配回答
        if "合同" in question and ("内容" in question or "服务" in question):
            return "根据知识库，合同的服务内容主要包括：\n1. 系统开发与部署服务\n2. 技术咨询与培训服务\n3. 系统维护与升级服务"
        elif "主题" in question or "议题" in question:
            return "根据知识库，本次会议的主题是：**Q4产品规划讨论**。"
        elif "决定" in question or "决议" in question or "事项" in question:
            return "根据知识库，会议决定了以下事项：\n1. 确定三个核心功能模块的开发优先级\n2. V2.0版本计划于11月底正式上线\n3. 新增2名研发人员支持项目开发\n4. 每周五下午召开项目进度同步会"
        elif "付款" in question or "费用" in question or "支付" in question:
            return "根据知识库，合同付款方式为分两期支付：\n1. 合同签订后支付50%\n2. 项目验收合格后支付剩余50%\n合同总费用为人民币________元。"
        elif "参会" in question or "人员" in question:
            return "根据知识库，参会人员包括：产品部张经理、研发部李工、运营部王主管。"
        else:
            return f"根据知识库中的相关文档，关于「{question}」的信息如下：\n（系统会基于检索到的上下文生成准确回答）\n\n注：当前为Mock演示模式，实际使用阿里云百炼大模型会生成更准确的答案。"


def print_separator(title=""):
    print()
    print("=" * 70)
    if title:
        print(f"  {title}")
        print("=" * 70)


def main():
    print_separator("Semantic Kernel 企业文档处理系统 - 完整演示")
    print("  LLM: Mock LLM (离线演示模式)")
    print("  RAG: ChromaDB + MockEmbedding (本地)")
    print("  架构: 插件化 + 语义函数 + 检索增强生成")
    print("=" * 70)

    # 初始化组件
    print("\n⏳ 正在初始化组件...")
    llm = MockLLM()
    loader = DocumentLoader(chunk_size=300, chunk_overlap=30)
    vs = VectorStore(
        persist_directory="./data/vector_db_mock_demo",
        collection_name="mock_demo",
        embedding=MockEmbedding(dimension=128)
    )
    vs.clear()  # 清空旧数据
    print("✅ 所有组件初始化完成")

    # ===== 演示1: 文档加载与分块 =====
    print_separator("【演示1】文档加载与分块")

    files = [
        "./data/documents/合同模板.txt",
        "./data/documents/会议纪要.txt"
    ]

    all_chunks = []
    for f in files:
        if os.path.exists(f):
            chunks = loader.load_and_split(f)
            all_chunks.extend(chunks)
            print(f"\n  📄 {os.path.basename(f)}:")
            print(f"     原文长度: {len(loader.load_document(f))} 字符")
            print(f"     分块数量: {len(chunks)} 块")
            print(f"     块大小: ~{Config.CHUNK_SIZE if False else 300} 字符（带重叠）")

    print(f"\n  📊 总计: {len(all_chunks)} 个文档块")

    # ===== 演示2: 文档处理（摘要+分类+提取） =====
    print_separator("【演示2】文档智能处理（摘要 + 分类 + 信息提取）")

    for f in files:
        if not os.path.exists(f):
            continue

        content = loader.load_document(f)
        name = os.path.basename(f)

        print(f"\n📄 文档: {name}")
        print(f"   📏 原文长度: {len(content)} 字符")

        # 分类
        classification = llm.classify(content)
        print(f"   🏷️  分类结果: {classification}")

        # 摘要
        print(f"   📝 生成摘要中...", end="", flush=True)
        summary = llm.summarize(content)
        print("\r   📝 文档摘要:")
        summary_lines = summary.split("。")
        for line in summary_lines[:3]:
            if line.strip():
                print(f"      • {line.strip()}。")

        # 信息提取
        print(f"   🔍 提取关键信息中...", end="", flush=True)
        key_info = llm.extract_key_info(content)
        print("\r   🔍 关键信息:")
        for k, v in key_info.items():
            if isinstance(v, list):
                v_str = "、".join(v[:3])
                if len(v) > 3:
                    v_str += f" 等{len(v)}项"
            else:
                v_str = str(v)
            print(f"      ▸ {k}: {v_str}")

    # ===== 演示3: 文档生成 =====
    print_separator("【演示3】AI文档生成")

    requirements = "生成一份Q4产品规划会议纪要，包含参会人员、讨论议题、决议事项"
    print(f"\n📝 生成要求: {requirements}")
    print(f"   ⏳ 正在生成...", end="", flush=True)

    document = llm.generate_document(requirements)
    print(f"\r   ✅ 生成完成 ({len(document)} 字符)")
    print("-" * 60)
    lines = document.split("\n")
    for line in lines[:12]:
        print(f"   {line}")
    if len(lines) > 12:
        print(f"   ...（共{len(lines)}行）")
    print("-" * 60)

    # ===== 演示4: RAG知识库构建 =====
    print_separator("【演示4】RAG知识库构建")

    print("\n📚 正在向量化并存入 ChromaDB...")
    vs.add_chunks(all_chunks)

    stats = {
        "total_chunks": vs.count(),
        "documents": vs.list_documents()
    }
    print(f"   ✅ 知识库构建完成")
    print(f"   📊 向量库统计:")
    print(f"      • 总块数: {stats['total_chunks']}")
    print(f"      • 文档数: {len(stats['documents'])}")
    print(f"      • 文档列表: {', '.join(stats['documents'])}")
    print(f"      • 存储位置: ./data/vector_db_mock_demo (本地持久化)")

    # ===== 演示5: 语义检索 =====
    print_separator("【演示5】语义检索（余弦相似度）")

    queries = [
        ("合同服务内容", "合同模板.txt"),
        ("会议讨论的主题", "会议纪要.txt"),
        ("付款方式和费用", "合同模板.txt")
    ]

    for query, expected_source in queries:
        print(f"\n  🔎 查询: \"{query}\"")
        results = vs.search(query, top_k=2, threshold=0.1)
        for i, r in enumerate(results, 1):
            content_preview = r.chunk.content[:50].replace("\n", " ")
            print(f"     [{i}] {r.chunk.document_name} | 相似度: {r.score:.3f}")
            print(f"         内容: {content_preview}...")

    # ===== 演示6: RAG问答 =====
    print_separator("【演示6】RAG检索增强问答")

    questions = [
        "合同的服务内容包括哪些？",
        "这次会议的主题是什么？",
        "会议决定了哪些事项？",
        "合同的付款方式是怎样的？"
    ]

    for i, q in enumerate(questions, 1):
        print(f"\n  ❓ 问题{i}: {q}")
        print(f"     ⏳ 检索中...", end="", flush=True)

        # 检索
        context = vs.search_with_context(q, top_k=2)
        search_results = vs.search(q, top_k=2)
        sources = list(set([r.chunk.document_name for r in search_results]))

        print(f"\r     📚 检索到 {len(search_results)} 个相关片段")
        print(f"     🤖 生成答案中...", end="", flush=True)

        # LLM生成答案
        answer = llm.rag_qa(q, context)
        print("\r     💡 答案:")
        answer_lines = answer.split("\n")
        for line in answer_lines:
            print(f"        {line}")
        print(f"     📎 参考来源: {', '.join(sources)}")

    # ===== 项目架构总结 =====
    print_separator()
    print("  ✅ 所有演示完成！")
    print()
    print("  📐 项目架构:")
    print()
    print("     ┌─────────────────────────────────────────┐")
    print("     │           用户接口层 (CLI/API)          │")
    print("     └─────────────────┬───────────────────────┘")
    print("                       │")
    print("     ┌─────────────────▼───────────────────────┐")
    print("     │      文档处理器 (Semantic Kernel 架构)    │")
    print("     │  ┌─────────┬─────────┬─────────┐       │")
    print("     │  │  摘要   │  分类   │  提取   │ 生成  │")
    print("     │  └─────────┴─────────┴─────────┘       │")
    print("     └─────────────────┬───────────────────────┘")
    print("                       │")
    print("          ┌────────────┴────────────┐")
    print("          │                         │")
    print("     ┌────▼────┐              ┌─────▼─────┐")
    print("     │  LLM层  │              │  RAG 检索层 │")
    print("     │ 阿里云  │              │ ChromaDB  │")
    print("     │ 百炼   │              │ 本地向量库 │")
    print("     └─────────┘              └─────┬─────┘")
    print("                                    │")
    print("                              ┌─────▼─────┐")
    print("                              │ 本地Embedding  │")
    print("                              │ sentence- │")
    print("                              │ transformers │")
    print("                              └───────────┘")
    print()
    print("  🎯 核心技术点:")
    print("    • 插件化架构（Plugin/Skill 设计模式）")
    print("    • 语义函数（Semantic Function）设计")
    print("    • RAG 检索增强生成（检索 + 生成）")
    print("    • 本地向量数据库（ChromaDB 持久化）")
    print("    • 递归文档分块（段落→句子→字符）")
    print("    • 多 LLM 提供商支持（阿里云/OpenAI/本地）")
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
