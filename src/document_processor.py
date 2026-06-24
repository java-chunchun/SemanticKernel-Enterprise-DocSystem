# ============================================
# Semantic Kernel 企业文档处理核心模块
# 实现文档摘要、提取、分类、生成、RAG检索等功能
# ============================================

import os
import logging
from typing import Dict, List, Any, Optional
from pathlib import Path

# OpenAI SDK
from openai import AsyncOpenAI

# Semantic Kernel核心
import semantic_kernel as sk
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion, OpenAITextEmbedding

from config import Config
from document_loader import DocumentLoader
from vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)

# 降低第三方库的日志级别，避免输出过多信息
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("chromadb").setLevel(logging.WARNING)


class DocumentProcessor:
    """
    企业文档处理器

    基于Semantic Kernel构建，提供：
    1. 文档摘要生成
    2. 关键信息提取
    3. 文档分类
    4. 文档生成
    5. RAG检索增强问答（本地向量库）
    6. 知识库管理
    """

    def __init__(self, use_rag: bool = True):
        """
        初始化文档处理器

        参数：
            use_rag: 是否启用RAG功能（需要本地Embedding模型）
        """
        self.kernel = sk.Kernel()
        self._setup_services()
        self._setup_plugins()

        # RAG 组件
        self.use_rag = use_rag
        self.document_loader: Optional[DocumentLoader] = None
        self.vector_store: Optional[VectorStore] = None

        if use_rag:
            self._setup_rag()

        logger.info("文档处理器初始化完成")

    def _setup_services(self):
        """
        配置AI服务

        Semantic Kernel使用kernel.add_service添加服务
        支持 OpenAI / 阿里云百炼（兼容OpenAI协议）

        说明：Semantic Kernel 1.x 通过传入自定义 async_client 来支持自定义 base_url
        """
        # 根据配置选择提供商
        if Config.LLM_PROVIDER == "aliyun":
            api_key = Config.ALIYUN_API_KEY
            base_url = Config.ALIYUN_BASE_URL
            logger.info(f"使用阿里云百炼作为LLM提供商 (模型: {Config.LLM_MODEL})")
        else:
            api_key = Config.OPENAI_API_KEY
            base_url = Config.OPENAI_BASE_URL
            logger.info(f"使用OpenAI作为LLM提供商 (模型: {Config.LLM_MODEL})")

        # 创建自定义OpenAI异步客户端（用于设置自定义base_url）
        chat_client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        embedding_client = AsyncOpenAI(api_key=api_key, base_url=base_url)

        # 添加ChatCompletion服务
        self.kernel.add_service(
            OpenAIChatCompletion(
                service_id="chat",
                ai_model_id=Config.LLM_MODEL,
                async_client=chat_client
            )
        )

        # 添加Embedding服务（云端，备用）
        self.kernel.add_service(
            OpenAITextEmbedding(
                service_id="embedding",
                ai_model_id=Config.EMBEDDING_MODEL,
                async_client=embedding_client
            )
        )

        logger.info("AI服务配置完成")

    def _setup_plugins(self):
        """
        配置插件（Skills）

        Semantic Kernel的插件是一组相关功能的集合
        """
        # 定义文档处理插件
        document_plugin = {
            "summarize": self._create_summarize_function(),
            "extract_key_info": self._create_extract_function(),
            "classify": self._create_classify_function(),
            "generate_report": self._create_generate_function(),
            "rag_qa": self._create_rag_qa_function(),
        }

        self.kernel.import_plugin_from_object(
            document_plugin,
            plugin_name="DocumentPlugin"
        )

        logger.info("插件配置完成")

    def _setup_rag(self):
        """配置RAG组件（本地向量库+本地Embedding）"""
        try:
            self.document_loader = DocumentLoader()
            self.vector_store = VectorStore()
            logger.info("RAG组件初始化完成（本地向量库模式）")
        except Exception as e:
            logger.warning(f"RAG组件初始化失败: {e}，将以无RAG模式运行")
            self.use_rag = False

    # ==========================================
    # 语义函数定义
    # ==========================================

    def _create_summarize_function(self):
        """创建摘要生成函数"""
        prompt = """请对以下文档生成摘要。

文档内容：
{{$input}}

要求：
1. 摘要长度不超过200字
2. 包含核心要点
3. 使用简洁的语言

摘要："""

        return self.kernel.create_semantic_function(
            prompt,
            function_name="summarize",
            plugin_name="DocumentPlugin",
            max_tokens=500,
            temperature=0.3
        )

    def _create_extract_function(self):
        """创建信息提取函数"""
        prompt = """从以下文档中提取关键信息。

文档内容：
{{$input}}

请提取以下信息（JSON格式）：
- 文档类型
- 关键日期
- 涉及人员
- 重要数字
- 核心决策

提取结果："""

        return self.kernel.create_semantic_function(
            prompt,
            function_name="extract_key_info",
            plugin_name="DocumentPlugin",
            max_tokens=800,
            temperature=0.2
        )

    def _create_classify_function(self):
        """创建文档分类函数"""
        prompt = """对以下文档进行分类。

文档内容：
{{$input}}

可选类别：
- 合同/协议
- 会议纪要
- 技术文档
- 财务报告
- 人事文件
- 其他

分类结果（只输出类别名称）："""

        return self.kernel.create_semantic_function(
            prompt,
            function_name="classify",
            plugin_name="DocumentPlugin",
            max_tokens=50,
            temperature=0.1
        )

    def _create_generate_function(self):
        """创建文档生成函数"""
        prompt = """根据以下要求生成文档。

要求：
{{$input}}

请生成专业、规范的文档内容。"""

        return self.kernel.create_semantic_function(
            prompt,
            function_name="generate_report",
            plugin_name="DocumentPlugin",
            max_tokens=1500,
            temperature=0.5
        )

    def _create_rag_qa_function(self):
        """创建RAG问答函数"""
        prompt = """请根据以下参考资料回答用户的问题。
如果参考资料中没有相关信息，请诚实回答"根据现有资料无法回答该问题"，不要编造答案。

参考资料：
{{$context}}

用户问题：
{{$question}}

回答要求：
1. 基于参考资料回答，不要编造
2. 回答要准确、简洁
3. 如果资料中有多个相关点，请分点说明

答案："""

        return self.kernel.create_semantic_function(
            prompt,
            function_name="rag_qa",
            plugin_name="DocumentPlugin",
            max_tokens=800,
            temperature=0.2
        )

    # ==========================================
    # 基础文档处理方法
    # ==========================================

    def load_document(self, file_path: str) -> str:
        """
        加载文档内容

        参数：
            file_path: 文档路径

        返回：
            文档文本内容
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        with open(path, "r", encoding="utf-8") as f:
            content = f.read()

        logger.info(f"已加载文档: {path.name} ({len(content)} 字符)")
        return content

    def summarize(self, content: str) -> str:
        """
        生成文档摘要

        参数：
            content: 文档内容

        返回：
            摘要文本
        """
        logger.info("生成文档摘要...")

        result = self.kernel.invoke(
            self.kernel.plugins["DocumentPlugin"]["summarize"],
            input=content
        )

        summary = str(result)
        logger.info(f"摘要生成完成: {summary[:100]}...")
        return summary

    def extract_key_info(self, content: str) -> Dict[str, Any]:
        """
        提取关键信息

        参数：
            content: 文档内容

        返回：
            关键信息字典
        """
        logger.info("提取关键信息...")

        result = self.kernel.invoke(
            self.kernel.plugins["DocumentPlugin"]["extract_key_info"],
            input=content
        )

        # 尝试解析JSON
        try:
            import json
            info = json.loads(str(result))
            logger.info(f"关键信息提取完成: {list(info.keys())}")
            return info
        except Exception:
            logger.warning("无法解析为JSON，返回原始文本")
            return {"raw": str(result)}

    def classify(self, content: str) -> str:
        """
        文档分类

        参数：
            content: 文档内容

        返回：
            分类结果
        """
        logger.info("进行文档分类...")

        result = self.kernel.invoke(
            self.kernel.plugins["DocumentPlugin"]["classify"],
            input=content
        )

        classification = str(result).strip()
        logger.info(f"分类结果: {classification}")
        return classification

    def generate_document(self, requirements: str) -> str:
        """
        根据要求生成文档

        参数：
            requirements: 文档要求

        返回：
            生成的文档内容
        """
        logger.info("生成文档...")

        result = self.kernel.invoke(
            self.kernel.plugins["DocumentPlugin"]["generate_report"],
            input=requirements
        )

        document = str(result)
        logger.info(f"文档生成完成: {len(document)} 字符")
        return document

    def process_document(self, file_path: str) -> Dict[str, Any]:
        """
        完整处理文档

        执行摘要、分类、信息提取等全部操作

        参数：
            file_path: 文档路径

        返回：
            处理结果字典
        """
        logger.info(f"开始处理文档: {file_path}")

        # 加载文档
        content = self.load_document(file_path)

        # 执行各种处理
        result = {
            "file_name": Path(file_path).name,
            "content_length": len(content),
            "summary": self.summarize(content),
            "classification": self.classify(content),
            "key_info": self.extract_key_info(content)
        }

        logger.info("文档处理完成")
        return result

    # ==========================================
    # RAG 知识库管理方法
    # ==========================================

    def _ensure_rag_enabled(self):
        """确保RAG功能已启用"""
        if not self.use_rag or not self.vector_store:
            raise RuntimeError("RAG功能未启用，请在初始化时设置 use_rag=True")

    def add_to_knowledge_base(self, file_path: str) -> int:
        """
        将文档添加到知识库（向量化存储）

        参数：
            file_path: 文档路径

        返回：
            添加的块数量
        """
        self._ensure_rag_enabled()
        logger.info(f"添加文档到知识库: {file_path}")

        chunks = self.document_loader.load_and_split(file_path)
        self.vector_store.add_chunks(chunks)
        return len(chunks)

    def add_directory_to_knowledge_base(self, dir_path: str) -> int:
        """
        批量添加目录下所有文档到知识库

        参数：
            dir_path: 目录路径

        返回：
            添加的总块数量
        """
        self._ensure_rag_enabled()
        logger.info(f"批量添加目录到知识库: {dir_path}")

        before_count = self.vector_store.count()
        self.vector_store.add_directory(dir_path)
        after_count = self.vector_store.count()
        return after_count - before_count

    def search_knowledge_base(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        """
        在知识库中检索相关内容

        参数：
            query: 查询文本
            top_k: 返回结果数量

        返回：
            检索结果列表
        """
        self._ensure_rag_enabled()

        results = self.vector_store.search(query, top_k=top_k)
        return [
            {
                "content": r.chunk.content,
                "source": r.chunk.document_name,
                "score": r.score,
                "rank": r.rank
            }
            for r in results
        ]

    def rag_question_answer(self, question: str, top_k: int = None) -> Dict[str, Any]:
        """
        RAG检索增强问答

        先从知识库检索相关内容，再基于检索结果回答问题

        参数：
            question: 用户问题
            top_k: 检索块数量

        返回：
            包含答案和检索上下文的字典
        """
        self._ensure_rag_enabled()
        logger.info(f"RAG问答: {question[:50]}...")

        # 第一步：检索相关内容
        context = self.vector_store.search_with_context(question, top_k=top_k)

        if not context:
            return {
                "question": question,
                "answer": "知识库中未找到相关内容。",
                "context": "",
                "sources": []
            }

        # 第二步：基于上下文回答问题
        result = self.kernel.invoke(
            self.kernel.plugins["DocumentPlugin"]["rag_qa"],
            context=context,
            question=question
        )

        answer = str(result)

        # 获取来源文档
        search_results = self.vector_store.search(question, top_k=top_k)
        sources = list(set([r.chunk.document_name for r in search_results]))

        logger.info(f"RAG问答完成，答案长度: {len(answer)} 字符")
        return {
            "question": question,
            "answer": answer,
            "context": context,
            "sources": sources
        }

    def get_knowledge_base_stats(self) -> Dict[str, Any]:
        """
        获取知识库统计信息

        返回：
            统计信息字典
        """
        self._ensure_rag_enabled()

        return {
            "total_chunks": self.vector_store.count(),
            "documents": self.vector_store.list_documents(),
            "embedding_mode": Config.EMBEDDING_MODE,
            "vector_db_path": Config.VECTOR_DB_PATH,
        }

    def clear_knowledge_base(self):
        """清空知识库"""
        self._ensure_rag_enabled()
        self.vector_store.clear()
        logger.info("知识库已清空")
