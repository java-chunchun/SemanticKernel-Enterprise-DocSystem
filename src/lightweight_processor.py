# ============================================
# 轻量级文档处理器（直接使用 OpenAI SDK）
# 用于快速验证和演示，接口与 Semantic Kernel 版本一致
# ============================================

import os
import logging
from typing import Dict, List, Any, Optional
from pathlib import Path
from openai import OpenAI

from config import Config
from document_loader import DocumentLoader
from vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)

# 降低第三方库的日志级别，避免输出过多信息
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("chromadb").setLevel(logging.WARNING)


class LightweightProcessor:
    """
    轻量级文档处理器

    直接使用 OpenAI SDK 调用 LLM，不依赖 Semantic Kernel。
    接口与 DocumentProcessor 保持一致，便于无缝切换。

    功能：
    1. 文档摘要生成
    2. 关键信息提取
    3. 文档分类
    4. 文档生成
    5. RAG检索增强问答
    6. 知识库管理
    """

    def __init__(self, use_rag: bool = True):
        """
        初始化文档处理器

        参数：
            use_rag: 是否启用RAG功能
        """
        self._setup_client()

        # RAG 组件
        self.use_rag = use_rag
        self.document_loader: Optional[DocumentLoader] = None
        self.vector_store: Optional[VectorStore] = None

        if use_rag:
            self._setup_rag()

        logger.info("轻量级文档处理器初始化完成")

    def _setup_client(self):
        """配置 OpenAI 客户端"""
        if Config.LLM_PROVIDER == "aliyun":
            api_key = Config.ALIYUN_API_KEY
            base_url = Config.ALIYUN_BASE_URL
            logger.info(f"使用阿里云百炼作为LLM提供商 (模型: {Config.LLM_MODEL})")
        else:
            api_key = Config.OPENAI_API_KEY
            base_url = Config.OPENAI_BASE_URL
            logger.info(f"使用OpenAI作为LLM提供商 (模型: {Config.LLM_MODEL})")

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = Config.LLM_MODEL
        logger.info("AI服务配置完成")

    def _setup_rag(self):
        """配置RAG组件"""
        try:
            self.document_loader = DocumentLoader()
            self.vector_store = VectorStore()
            logger.info("RAG组件初始化完成（本地向量库模式）")
        except Exception as e:
            logger.warning(f"RAG组件初始化失败: {e}，将以无RAG模式运行")
            self.use_rag = False

    def _chat(self, system_prompt: str, user_prompt: str, temperature: float = None) -> str:
        """
        统一的聊天调用接口

        参数：
            system_prompt: 系统提示词
            user_prompt: 用户提示词
            temperature: 温度

        返回：
            模型回复文本

        异常：
            LLMServiceError: LLM服务异常（封装后的友好异常）
        """
        if temperature is None:
            temperature = Config.TEMPERATURE

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=temperature
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            raise self._wrap_llm_error(e)

    def _wrap_llm_error(self, error: Exception) -> Exception:
        """
        将LLM原始错误包装为友好的中文错误提示
        """
        error_msg = str(error)

        # API Key 错误
        if "401" in error_msg or "invalid_api_key" in error_msg or "Incorrect API key" in error_msg:
            return RuntimeError(
                "❌ API Key 不正确或已失效\n"
                "   请检查环境变量 ALIYUN_API_KEY 或 OPENAI_API_KEY 是否配置正确\n"
                "   阿里云百炼 API Key 获取地址: https://bailian.console.aliyun.com/"
            )

        # 欠费/额度不足
        elif "400" in error_msg and ("Arrearage" in error_msg or "欠费" in error_msg or "overdue" in error_msg):
            return RuntimeError(
                "❌ 账户已欠费或额度不足\n"
                "   请前往阿里云百炼控制台充值或检查额度: https://bailian.console.aliyun.com/"
            )

        # 模型不存在
        elif "model_not_found" in error_msg or "model does not exist" in error_msg:
            return RuntimeError(
                f"❌ 模型不存在: {self.model}\n"
                f"   请检查 LLM_MODEL 配置是否正确\n"
                f"   阿里云百炼可用模型: qwen-plus, qwen-turbo, qwen-max 等"
            )

        # 网络错误
        elif "Connection" in error_msg or "timeout" in error_msg.lower() or "网络" in error_msg:
            return RuntimeError(
                "❌ 网络连接失败\n"
                "   请检查网络连接是否正常，或 API 地址是否配置正确"
            )

        # 速率限制
        elif "rate_limit" in error_msg or "429" in error_msg or "频率" in error_msg:
            return RuntimeError(
                "❌ 请求频率过高，触发限流\n"
                "   请稍后再试，或降低请求频率"
            )

        # 其他错误
        else:
            return RuntimeError(f"❌ LLM 服务调用失败: {error}")

    # ==========================================
    # 基础文档处理方法
    # ==========================================

    def load_document(self, file_path: str) -> str:
        """
        加载文档内容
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
        """
        logger.info("生成文档摘要...")

        system_prompt = "你是一个专业的文档摘要专家，擅长提取文档核心要点。"
        user_prompt = f"""请对以下文档生成摘要。

文档内容：
{content}

要求：
1. 摘要长度不超过200字
2. 包含核心要点
3. 使用简洁的语言

摘要："""

        summary = self._chat(system_prompt, user_prompt, temperature=0.3)
        logger.info(f"摘要生成完成: {summary[:100]}...")
        return summary

    def extract_key_info(self, content: str) -> Dict[str, Any]:
        """
        提取关键信息
        """
        logger.info("提取关键信息...")

        system_prompt = "你是一个信息提取专家，擅长从文档中提取结构化信息。"
        user_prompt = f"""从以下文档中提取关键信息。

文档内容：
{content}

请提取以下信息（JSON格式）：
- 文档类型
- 关键日期
- 涉及人员
- 重要数字
- 核心决策

提取结果（只输出JSON）："""

        result = self._chat(system_prompt, user_prompt, temperature=0.2)

        # 尝试解析JSON
        try:
            import json
            info = json.loads(result)
            logger.info(f"关键信息提取完成: {list(info.keys())}")
            return info
        except Exception:
            logger.warning("无法解析为JSON，返回原始文本")
            return {"raw": result}

    def classify(self, content: str) -> str:
        """
        文档分类
        """
        logger.info("进行文档分类...")

        categories = ["合同/协议", "会议纪要", "技术文档", "财务报告", "人事文件", "其他"]
        system_prompt = "你是一个文档分类专家，只输出类别名称。"
        user_prompt = f"""对以下文档进行分类。

文档内容：
{content}

可选类别：
{', '.join(categories)}

分类结果（只输出类别名称）："""

        classification = self._chat(system_prompt, user_prompt, temperature=0.1)
        logger.info(f"分类结果: {classification}")
        return classification

    def generate_document(self, requirements: str) -> str:
        """
        根据要求生成文档
        """
        logger.info("生成文档...")

        system_prompt = "你是一个专业的文档撰写助手，擅长生成各类专业文档。"
        user_prompt = f"""根据以下要求生成文档。

要求：
{requirements}

请生成专业、规范的文档内容。"""

        document = self._chat(system_prompt, user_prompt, temperature=0.5)
        logger.info(f"文档生成完成: {len(document)} 字符")
        return document

    def process_document(self, file_path: str) -> Dict[str, Any]:
        """
        完整处理文档

        执行摘要、分类、信息提取等全部操作
        """
        logger.info(f"开始处理文档: {file_path}")

        content = self.load_document(file_path)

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
        将文档添加到知识库
        """
        self._ensure_rag_enabled()
        logger.info(f"添加文档到知识库: {file_path}")

        chunks = self.document_loader.load_and_split(file_path)
        self.vector_store.add_chunks(chunks)
        return len(chunks)

    def add_directory_to_knowledge_base(self, dir_path: str) -> int:
        """
        批量添加目录下所有文档到知识库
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
        system_prompt = "你是一个基于知识库的问答助手。请根据参考资料回答用户的问题。如果参考资料中没有相关信息，请诚实回答'根据现有资料无法回答该问题'，不要编造答案。"
        user_prompt = f"""参考资料：
{context}

用户问题：
{question}

回答要求：
1. 基于参考资料回答，不要编造
2. 回答要准确、简洁
3. 如果资料中有多个相关点，请分点说明

答案："""

        answer = self._chat(system_prompt, user_prompt, temperature=0.2)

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
