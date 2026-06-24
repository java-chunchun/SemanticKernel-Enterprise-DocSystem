# ============================================
# 文档加载与分块模块
# 支持多种格式文档的加载、解析和语义分块
# ============================================

import os
import logging
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass, field

from config import Config

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """文档块数据结构"""
    chunk_id: str
    content: str
    document_name: str
    chunk_index: int
    metadata: Dict[str, Any] = field(default_factory=dict)


class DocumentLoader:
    """
    文档加载器

    支持的文档格式：
    - .txt: 纯文本
    - .md: Markdown
    - .docx: Word文档（可选）
    - .pdf: PDF文档（可选）

    分块策略：
    - 递归字符分块（优先按段落、句子、字符切分）
    - 带重叠的滑动窗口
    """

    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        self.chunk_size = chunk_size or Config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or Config.CHUNK_OVERLAP
        logger.info(f"文档加载器初始化完成 (chunk_size={self.chunk_size}, overlap={self.chunk_overlap})")

    def load_document(self, file_path: str) -> str:
        """
        加载单个文档，返回纯文本内容

        参数：
            file_path: 文档路径

        返回：
            文档文本内容
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        suffix = path.suffix.lower()

        if suffix in ['.txt', '.md']:
            content = self._load_text(path)
        elif suffix == '.docx':
            content = self._load_docx(path)
        elif suffix == '.pdf':
            content = self._load_pdf(path)
        else:
            logger.warning(f"不支持的格式 {suffix}，尝试按文本读取")
            content = self._load_text(path)

        logger.info(f"已加载文档: {path.name} ({len(content)} 字符)")
        return content

    def load_directory(self, dir_path: str) -> Dict[str, str]:
        """
        批量加载目录下的所有文档

        参数：
            dir_path: 目录路径

        返回：
            {文件名: 内容} 字典
        """
        path = Path(dir_path)
        if not path.is_dir():
            raise NotADirectoryError(f"目录不存在: {dir_path}")

        documents = {}
        supported_suffixes = ['.txt', '.md', '.docx', '.pdf']

        for file_path in path.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in supported_suffixes:
                try:
                    content = self.load_document(str(file_path))
                    documents[file_path.name] = content
                except Exception as e:
                    logger.warning(f"加载文档失败 {file_path}: {e}")

        logger.info(f"从 {dir_path} 加载了 {len(documents)} 个文档")
        return documents

    def split_text(self, text: str, document_name: str = "unknown") -> List[DocumentChunk]:
        """
        将文本分块

        参数：
            text: 文本内容
            document_name: 文档名称（用于元数据）

        返回：
            DocumentChunk 列表
        """
        chunks = self._recursive_split(text)
        document_chunks = []

        for i, chunk_text in enumerate(chunks):
            chunk = DocumentChunk(
                chunk_id=f"{document_name}_chunk_{i}",
                content=chunk_text,
                document_name=document_name,
                chunk_index=i,
                metadata={
                    "source": document_name,
                    "chunk_index": i,
                    "char_count": len(chunk_text)
                }
            )
            document_chunks.append(chunk)

        logger.info(f"文档 {document_name} 被分为 {len(document_chunks)} 个块")
        return document_chunks

    def load_and_split(self, file_path: str) -> List[DocumentChunk]:
        """
        加载文档并分块（便捷方法）

        参数：
            file_path: 文档路径

        返回：
            DocumentChunk 列表
        """
        content = self.load_document(file_path)
        document_name = Path(file_path).name
        return self.split_text(content, document_name)

    def _load_text(self, path: Path) -> str:
        """加载纯文本文件"""
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    def _load_docx(self, path: Path) -> str:
        """加载Word文档"""
        try:
            from docx import Document
            doc = Document(str(path))
            paragraphs = [p.text for p in doc.paragraphs]
            return "\n".join(paragraphs)
        except ImportError:
            raise ImportError("请安装 python-docx: pip install python-docx")

    def _load_pdf(self, path: Path) -> str:
        """加载PDF文档"""
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(str(path))
            pages = [page.extract_text() for page in reader.pages]
            return "\n".join(pages)
        except ImportError:
            raise ImportError("请安装 PyPDF2: pip install PyPDF2")

    def _recursive_split(self, text: str) -> List[str]:
        """
        递归字符分块

        分块优先级：
        1. 按段落（\n\n）
        2. 按换行（\n）
        3. 按句子（。！？.!?）
        4. 按字符
        """
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        chunks = []
        current_chunk = ""

        # 尝试按段落切分
        separators = ["\n\n", "\n", "。", "！", "？", ".", "!", "?", "，", ",", " ", ""]

        for separator in separators:
            if separator == "":
                # 最后按字符切分
                return self._split_by_chars(text)

            if separator in text:
                pieces = text.split(separator)
                for piece in pieces:
                    piece_with_sep = piece + separator if piece else ""
                    if not piece_with_sep.strip():
                        continue

                    if len(current_chunk) + len(piece_with_sep) <= self.chunk_size:
                        current_chunk += piece_with_sep
                    else:
                        if current_chunk.strip():
                            chunks.append(current_chunk.strip())
                        # 如果单个piece就超过chunk_size，递归切分
                        if len(piece_with_sep) > self.chunk_size:
                            sub_chunks = self._recursive_split(piece_with_sep)
                            chunks.extend(sub_chunks)
                            current_chunk = ""
                        else:
                            # 添加重叠
                            if self.chunk_overlap > 0 and chunks:
                                overlap_text = chunks[-1][-self.chunk_overlap:]
                                current_chunk = overlap_text + piece_with_sep
                            else:
                                current_chunk = piece_with_sep

                if current_chunk.strip():
                    chunks.append(current_chunk.strip())

                # 过滤空块
                chunks = [c for c in chunks if c.strip()]

                if chunks:
                    return chunks

        return self._split_by_chars(text)

    def _split_by_chars(self, text: str) -> List[str]:
        """按字符数硬切分（带重叠）"""
        chunks = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk.strip())
            start = end - self.chunk_overlap
            if start >= text_len:
                break

        return chunks
