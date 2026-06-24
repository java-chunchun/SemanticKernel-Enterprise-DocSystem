# Semantic Kernel 企业文档处理系统

基于 **Semantic Kernel** 框架 + **本地RAG** 构建的企业级文档处理系统，支持文档摘要、分类、信息提取、文档生成和知识库问答。

## 核心功能

### 基础文档处理
- **文档摘要**：自动生成文档摘要，压缩比约10:1
- **智能分类**：自动识别文档类型（合同/会议纪要/技术文档等）
- **信息提取**：提取关键信息和实体（JSON格式输出）
- **文档生成**：根据要求生成专业文档

### RAG 知识库（本地部署）
- **本地向量库**：基于 ChromaDB 的持久化向量存储
- **本地Embedding**：基于 sentence-transformers，完全离线运行
- **语义检索**：余弦相似度检索，支持 Top-K 和阈值过滤
- **检索增强问答**：RAG模式，基于知识库内容回答问题
- **知识库管理**：支持单文件/目录批量导入、删除、清空

## 技术栈

| 组件 | 技术 |
|------|------|
| AI框架 | Semantic Kernel 1.0 |
| LLM | 阿里云百炼（默认）/ OpenAI / 本地模型 |
| 架构 | 插件化（Plugin/Skill） |
| 向量数据库 | ChromaDB（本地持久化） |
| Embedding | sentence-transformers（本地/离线） |
| 文档格式 | TXT / Markdown / Word / PDF |
| 测试框架 | pytest |

## 项目结构

```
├── src/
│   ├── config.py              # 系统配置
│   ├── document_processor.py  # 核心处理器（Semantic Kernel）
│   ├── document_loader.py     # 文档加载与分块
│   └── vector_store.py        # 向量存储与检索（RAG）
├── tests/
│   └── test_processor.py      # 单元测试
├── data/
│   ├── documents/             # 示例文档
│   └── vector_db/             # 向量数据库（自动生成）
├── docs/
│   ├── README.md
│   └── 部署文档.md
├── main.py                    # 系统入口
└── requirements.txt           # 依赖清单
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
# ========== LLM 配置 ==========
# LLM提供商：aliyun（默认，阿里云百炼）或 openai
export LLM_PROVIDER="aliyun"

# 阿里云百炼 API Key（推荐）
export ALIYUN_API_KEY="sk-your-aliyun-key-here"

# 或使用 OpenAI API
# export LLM_PROVIDER="openai"
# export OPENAI_API_KEY="sk-your-openai-key-here"

# 模型名称
export LLM_MODEL="qwen-plus"   # 阿里云：qwen-plus / qwen-turbo / qwen-max
                                # OpenAI：gpt-4-turbo / gpt-3.5-turbo

# ========== Embedding 配置 ==========
# Embedding模式：local（默认，本地离线）或 openai
export EMBEDDING_MODE="local"

# 本地Embedding模型，默认 paraphrase-multilingual-MiniLM-L12-v2
export LOCAL_EMBEDDING_MODEL="paraphrase-multilingual-MiniLM-L12-v2"
```

### 3. 运行演示

```bash
# 完整演示（包含RAG）
python main.py --demo

# 纯CLI交互模式
python main.py

# 禁用RAG模式（轻量运行）
python main.py --no-rag
```

### 4. 运行测试

```bash
pytest tests/ -v
```

## RAG 架构说明

### 本地RAG方案优势

- **完全离线**：Embedding 使用 sentence-transformers 在本地运行，无需调用API
- **数据安全**：向量数据存储在本地 ChromaDB，不上传云端
- **成本为零**：Embedding 和检索都在本地，无API费用
- **快速响应**：本地向量检索毫秒级返回

### 技术选型

| 模块 | 选型 | 说明 |
|------|------|------|
| 向量数据库 | ChromaDB | 纯Python，轻量级，持久化存储 |
| Embedding模型 | paraphrase-multilingual-MiniLM-L12-v2 | 多语言支持，384维，速度快 |
| 分块策略 | 递归字符分块 | 按段落→句子→字符优先级切分 |
| 相似度算法 | 余弦相似度 | ChromaDB HNSW索引 |

### RAG 工作流程

```
用户问题
    ↓
本地Embedding模型生成查询向量
    ↓
ChromaDB向量检索（Top-K + 阈值过滤）
    ↓
拼接检索结果为上下文
    ↓
LLM基于上下文生成答案
    ↓
返回答案 + 引用来源
```

## 简历描述

> **Semantic Kernel 企业文档处理系统** | 独立开发 | 2024
> - 基于微软 Semantic Kernel 构建插件化文档处理系统，实现摘要、分类、提取、生成四大核心功能
> - 设计并实现本地 RAG（检索增强生成）方案，基于 ChromaDB + sentence-transformers，支持完全离线运行
> - 采用 Plugin/Skill 架构封装文档处理能力，支持 5 种语义函数动态扩展
> - 实现递归文档分块策略，支持 TXT/Markdown/Word/PDF 多格式文档解析
> - 支持批量文档处理与知识库问答，覆盖合同、会议纪要等多种企业文档场景

## 配置说明

### 主要配置项

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `LLM_MODEL` | gpt-4-turbo-preview | LLM模型名称 |
| `EMBEDDING_MODE` | local | Embedding模式：local/openai |
| `LOCAL_EMBEDDING_MODEL` | paraphrase-multilingual-MiniLM-L12-v2 | 本地Embedding模型 |
| `VECTOR_DB_PATH` | ./data/vector_db | 向量库存储路径 |
| `CHUNK_SIZE` | 500 | 文档分块大小（字符） |
| `CHUNK_OVERLAP` | 50 | 分块重叠大小（字符） |
| `TOP_K` | 3 | 检索返回块数 |
| `SIMILARITY_THRESHOLD` | 0.5 | 相似度阈值 |

### Embedding 模型选择

推荐模型（按速度/质量平衡排序）：

1. **paraphrase-multilingual-MiniLM-L12-v2**（推荐，默认）
   - 384维，速度快，支持多语言
   - 适合中文文档，体积小（~100MB）

2. **all-MiniLM-L6-v2**
   - 384维，英文效果好，速度极快
   - 中文效果一般

3. **paraphrase-multilingual-mpnet-base-v2**
   - 768维，质量更高，但速度较慢
   - 体积较大（~1GB）

## 扩展方向

- [ ] 增加重排序（Rerank）模块，提升检索精度
- [ ] 支持更多文档格式（Excel、PPT、图片OCR等）
- [ ] 增加 Web UI 界面（Streamlit/Gradio）
- [ ] 实现 RAG 评估（RAGAS）
- [ ] 支持多用户和权限管理
- [ ] 增加增量更新和版本管理
