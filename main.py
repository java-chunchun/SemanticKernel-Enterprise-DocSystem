#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ============================================
# Semantic Kernel 企业文档处理系统入口
# ============================================

import sys
import os
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

# 默认日志级别设为 WARNING，CLI 界面更干净
# 可通过环境变量 LOG_LEVEL=INFO 开启详细日志
log_level = os.getenv("LOG_LEVEL", "WARNING").upper()
logging.basicConfig(level=getattr(logging, log_level, logging.WARNING),
                    format="%(levelname)s:%(name)s:%(message)s")

import argparse
import json


def get_processor(use_rag: bool = True, engine: str = "auto"):
    """
    获取处理器实例

    参数：
        use_rag: 是否启用RAG
        engine: 引擎类型
            - auto: 自动选择（优先sk，失败则用lightweight）
            - sk: Semantic Kernel 版本
            - lightweight: 轻量级版本（直接调用OpenAI SDK）
    """
    if engine == "sk":
        from src.document_processor import DocumentProcessor
        return DocumentProcessor(use_rag=use_rag)
    elif engine == "lightweight":
        from src.lightweight_processor import LightweightProcessor
        return LightweightProcessor(use_rag=use_rag)
    else:
        # 自动选择：优先尝试 SK，失败则用 lightweight
        try:
            from src.document_processor import DocumentProcessor
            return DocumentProcessor(use_rag=use_rag)
        except Exception:
            print("⚠️  Semantic Kernel 版本不可用，使用轻量级版本")
            from src.lightweight_processor import LightweightProcessor
            return LightweightProcessor(use_rag=use_rag)


def run_cli(engine: str = "auto"):
    """命令行交互模式"""
    print("=" * 60)
    print("  Semantic Kernel 企业文档处理系统")
    print("=" * 60)

    try:
        processor = get_processor(use_rag=True, engine=engine)
    except Exception as e:
        print(f"\n❌ 初始化失败: {e}")
        return

    print("\n功能选择:")
    print("1. 处理文档（摘要+分类+提取）")
    print("2. 生成文档")
    print("3. RAG知识库 - 添加文档")
    print("4. RAG知识库 - 问答")
    print("5. RAG知识库 - 查看状态")
    print("6. 退出")

    while True:
        choice = input("\n选择 (1/2/3/4/5/6): ").strip()

        if choice == "6" or choice.lower() in ["quit", "exit"]:
            print("再见！")
            break

        elif choice == "1":
            file_path = input("请输入文档路径: ").strip()
            if os.path.exists(file_path):
                try:
                    print("\n⏳ 正在处理...")
                    result = processor.process_document(file_path)
                    print(f"\n✅ 处理完成!")
                    print(f"\n处理结果:")
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                except Exception as e:
                    print(f"\n❌ 处理失败: {e}")
            else:
                print("⚠️  文件不存在！")

        elif choice == "2":
            requirements = input("请输入文档要求: ").strip()
            if not requirements:
                print("\n⚠️  输入不合法：文档要求不能为空")
                print("   理由：AI需要知道你想生成什么文档才能进行创作")
                print('   示例："生成一份项目立项报告，包含项目背景、目标和预算"')
                continue
            if requirements.isdigit():
                print(f'\n⚠️  输入不合法：文档要求是纯数字（"{requirements}"）')
                print("   理由：纯数字无法表达你想生成什么样的文档")
                print('   建议：用自然语言描述你的需求')
                print('   示例："生成一份产品需求文档，包含功能列表和技术方案"')
                continue
            if len(requirements) < 5:
                print(f'\n⚠️  输入不合法：文档要求过短（当前仅 {len(requirements)} 个字）')
                print("   理由：描述太短无法让AI准确理解你的需求，生成的文档可能不符合预期")
                print('   建议：补充文档类型、用途、主要内容等信息')
                print('   示例："生成一份公司年会策划方案"')
                continue
            if len(requirements) > 2000:
                print(f'\n⚠️  输入不合法：文档要求过长（当前 {len(requirements)} 个字）')
                print("   理由：输入过长会导致Token消耗过大，且核心需求可能被淹没")
                print("   建议：精简需求描述，突出重点")
                continue
            try:
                print("\n⏳ 正在生成...")
                document = processor.generate_document(requirements)
                print(f"\n✅ 生成完成 ({len(document)} 字符)")
                print(f"\n生成的文档:\n{document}")
            except Exception as e:
                print(f"\n❌ 生成失败: {e}")

        elif choice == "3":
            path = input("请输入文档路径或目录路径: ").strip()
            try:
                if os.path.isfile(path):
                    print("\n⏳ 正在添加...")
                    count = processor.add_to_knowledge_base(path)
                    print(f"✅ 已添加 {count} 个文档块到知识库")
                elif os.path.isdir(path):
                    print("\n⏳ 正在批量添加...")
                    count = processor.add_directory_to_knowledge_base(path)
                    print(f"✅ 已添加 {count} 个文档块到知识库")
                else:
                    print("⚠️  路径不存在！")
            except Exception as e:
                print(f"\n❌ 添加失败: {e}")

        elif choice == "4":
            if not processor.use_rag:
                print("⚠️  RAG功能未启用！")
                continue
            question = input("请输入你的问题: ").strip()
            if not question:
                print("\n⚠️  输入不合法：问题不能为空")
                print("   理由：系统需要知道你想问什么才能从知识库中检索答案")
                print('   示例："合同的有效期是多久？"')
                continue
            if question.isdigit():
                print(f'\n⚠️  输入不合法：问题是纯数字（"{question}"）')
                print("   理由：纯数字无法表达你想查询什么内容")
                print("   建议：用自然语言描述你的问题")
                print('   示例："项目预算是多少？"')
                continue
            if len(question) < 2:
                print(f'\n⚠️  输入不合法：问题过短（当前仅 {len(question)} 个字）')
                print("   理由：问题太短无法准确理解你的意图，检索结果可能不相关")
                print("   建议：补充具体的文档名称或主题关键词")
                print('   示例："会议纪要里有哪些决议？"')
                continue
            if len(question) > 500:
                print(f'\n⚠️  输入不合法：问题过长（当前 {len(question)} 个字）')
                print("   理由：问题过长会干扰检索精度，核心查询意图可能被稀释")
                print("   建议：精简问题，突出关键词")
                continue
            try:
                print("\n⏳ 正在检索并生成答案...")
                result = processor.rag_question_answer(question)
                print(f"\n✅ 回答完成!")
                print(f"\n答案:\n{result['answer']}")
                if result['sources']:
                    print(f"\n参考来源: {', '.join(result['sources'])}")
            except Exception as e:
                print(f"\n❌ 问答失败: {e}")

        elif choice == "5":
            if not processor.use_rag:
                print("⚠️  RAG功能未启用！")
                continue
            try:
                stats = processor.get_knowledge_base_stats()
                print(f"\n📊 知识库状态:")
                print(f"  总块数: {stats['total_chunks']}")
                print(f"  文档数: {len(stats['documents'])}")
                print(f"  文档列表: {', '.join(stats['documents']) if stats['documents'] else '无'}")
                print(f"  Embedding模式: {stats['embedding_mode']}")
                print(f"  向量库路径: {stats['vector_db_path']}")
            except Exception as e:
                print(f"\n❌ 获取状态失败: {e}")

        else:
            print("⚠️  无效选择，请输入 1-6")


def run_demo(engine: str = "auto"):
    """演示模式"""
    print("=" * 60)
    print("  Semantic Kernel 文档处理演示")
    print("=" * 60)

    processor = get_processor(use_rag=True, engine=engine)

    # 处理合同
    print("\n【演示1】处理合同文档")
    print("-" * 60)
    contract = "./data/documents/合同模板.txt"
    if os.path.exists(contract):
        result = processor.process_document(contract)
        print(f"分类: {result['classification']}")
        print(f"摘要: {result['summary']}")

    # 处理会议纪要
    print("\n【演示2】处理会议纪要")
    print("-" * 60)
    meeting = "./data/documents/会议纪要.txt"
    if os.path.exists(meeting):
        result = processor.process_document(meeting)
        print(f"分类: {result['classification']}")
        print(f"摘要: {result['summary']}")

    # 生成文档
    print("\n【演示3】生成项目报告")
    print("-" * 60)
    requirements = "生成一份AI项目立项报告，包含项目背景、目标、技术方案和预算"
    document = processor.generate_document(requirements)
    print(document[:500] + "...")

    # RAG 知识库演示
    print("\n【演示4】RAG知识库 - 构建知识库")
    print("-" * 60)
    if processor.use_rag:
        data_dir = "./data/documents"
        count = processor.add_directory_to_knowledge_base(data_dir)
        print(f"已将 {data_dir} 中的文档添加到知识库，共 {count} 个块")

        stats = processor.get_knowledge_base_stats()
        print(f"知识库当前状态: {stats['total_chunks']} 个块, {len(stats['documents'])} 个文档")

        print("\n【演示5】RAG知识库 - 问答演示")
        print("-" * 60)
        questions = [
            "合同的有效期是多久？",
            "会议的参会人员有哪些？",
            "项目的预算是多少？"
        ]
        for q in questions:
            print(f"\n问: {q}")
            result = processor.rag_question_answer(q)
            print(f"答: {result['answer'][:200]}...")
            if result['sources']:
                print(f"   来源: {', '.join(result['sources'])}")
    else:
        print("RAG功能未启用，跳过RAG演示")


def main():
    parser = argparse.ArgumentParser(description="Semantic Kernel 文档处理")
    parser.add_argument("--demo", action="store_true", help="演示模式")
    parser.add_argument("--no-rag", action="store_true", help="禁用RAG功能")
    parser.add_argument("--engine", default="auto",
                        choices=["auto", "sk", "lightweight"],
                        help="引擎类型：auto(自动)/sk(Semantic Kernel)/lightweight(轻量级)")
    args = parser.parse_args()

    if args.demo:
        run_demo(engine=args.engine)
    else:
        run_cli(engine=args.engine)


if __name__ == "__main__":
    main()
