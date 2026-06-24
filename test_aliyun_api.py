#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用 OpenAI SDK 直接调用阿里云百炼（兼容 OpenAI 格式）
验证 API 可用性和基本功能
"""

from openai import OpenAI
import os

# 配置阿里云百炼
client = OpenAI(
    api_key=os.getenv("ALIYUN_API_KEY", "your-aliyun-api-key-here"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

MODEL = "qwen-plus"


def test_chat():
    """测试对话功能"""
    print("=" * 60)
    print("  【测试1】对话功能")
    print("=" * 60)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "你是一个专业的文档处理助手。"},
            {"role": "user", "content": "用一句话介绍一下你自己"}
        ],
        temperature=0.7
    )

    answer = response.choices[0].message.content
    print(f"\n  Q: 用一句话介绍一下你自己")
    print(f"  A: {answer}")
    print(f"\n  ✅ 对话功能正常")


def test_summarize():
    """测试摘要功能"""
    print("\n" + "=" * 60)
    print("  【测试2】文档摘要")
    print("=" * 60)

    with open("./data/documents/合同模板.txt", "r", encoding="utf-8") as f:
        content = f.read()

    print(f"\n  原文长度: {len(content)} 字符")

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "你是一个文档摘要专家。"},
            {"role": "user", "content": f"请对以下文档生成摘要，不超过200字：\n\n{content}"}
        ],
        temperature=0.3
    )

    summary = response.choices[0].message.content
    print(f"\n  摘要内容:")
    print(f"  {summary}")
    print(f"\n  ✅ 摘要功能正常")


def test_classify():
    """测试分类功能"""
    print("\n" + "=" * 60)
    print("  【测试3】文档分类")
    print("=" * 60)

    test_docs = [
        ("合同模板.txt", "./data/documents/合同模板.txt"),
        ("会议纪要.txt", "./data/documents/会议纪要.txt")
    ]

    categories = ["合同/协议", "会议纪要", "技术文档", "财务报告", "人事文件", "其他"]

    for name, path in test_docs:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()[:1000]

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "你是一个文档分类专家，只输出类别名称。"},
                {"role": "user", "content": f"对以下文档分类，从这些类别中选一个：{','.join(categories)}\n\n文档内容：{content}\n\n分类结果："}
            ],
            temperature=0.1
        )

        result = response.choices[0].message.content.strip()
        print(f"\n  {name} → {result}")

    print(f"\n  ✅ 分类功能正常")


def test_rag_qa():
    """测试 RAG 问答（模拟）"""
    print("\n" + "=" * 60)
    print("  【测试4】RAG检索增强问答（模拟）")
    print("=" * 60)

    # 读取上下文
    with open("./data/documents/会议纪要.txt", "r", encoding="utf-8") as f:
        context = f.read()

    question = "这次会议的主题是什么？"

    print(f"\n  问题: {question}")
    print(f"  上下文: 会议纪要.txt ({len(context)} 字符)")

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "请根据参考资料回答用户的问题。如果参考资料中没有相关信息，请诚实回答，不要编造。"},
            {"role": "user", "content": f"参考资料：\n{context}\n\n用户问题：{question}"}
        ],
        temperature=0.2
    )

    answer = response.choices[0].message.content
    print(f"\n  答案: {answer}")
    print(f"\n  ✅ RAG问答功能正常")


def main():
    print("\n" + "=" * 60)
    print("  阿里云百炼 API 功能验证")
    print("  模型: qwen-plus")
    print("=" * 60)

    try:
        test_chat()
        test_summarize()
        test_classify()
        test_rag_qa()

        print("\n" + "=" * 60)
        print("  ✅ 所有测试通过！阿里云百炼 API 工作正常")
        print("=" * 60)

    except Exception as e:
        print(f"\n  ❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
