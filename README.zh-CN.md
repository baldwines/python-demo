# mcp-rag

**把任意代码库变成可供 AI 编程助手检索的知识库。**

本项目用一条 Python 数据处理流水线，把源码与文档切成「块」、通过本地 [Ollama](https://ollama.com) 生成向量，存入 **SQLite**（含 **FTS5** 全文索引），再通过 **MCP（Model Context Protocol）** 对外提供语义检索与关键词查找工具。配置集中在一份 JSON，无需云端向量库即可本地运行。

```
你的代码 ──→ 分块器 ──→ Ollama 嵌入 ──→ SQLite + FTS5 ──→ MCP 服务 ──→ Claude Code 等客户端
           (按语言)      (本地、私有)     (向量 + 文本)
```

## 技术栈概览

| 层次 | 技术 |
|------|------|
| **语言与运行时** | Python 3.11+（Docker 镜像为 3.12） |
| **MCP 服务** | 官方 Python SDK：`mcp` 包中的 `FastMCP`，**stdio** 传输 |
| **HTTP 客户端** | `httpx`（调用 Ollama 嵌入 API、Docker 启动脚本里探活） |
| **数值计算** | `numpy`（向量归一化、启动时加载全量嵌入矩阵，查询时用点积做余弦相似度） |
| **存储与检索** | SQLite（嵌入以二进制 BLOB 存储）；**FTS5** 关键词检索；可选 **混合检索（向量 + BM25）** 与 **RRF（Reciprocal Rank Fusion）** 融合 |
| **嵌入模型** | 默认对接 Ollama，常用 `nomic-embed-text`（768 维，与 `search_document:` / `search_query:` 前缀约定一致） |
| **可选重排序** | `sentence-transformers` 的 **CrossEncoder**，默认 **ONNX** 后端（`reranker.enabled`）；需额外安装依赖 |
| **分块策略** | Python `ast`、C# 大括号深度扫描、Markdown 标题切分、`.digest` 解析、通用整文件分块等（可注册扩展） |
| **流水线** | `asyncio` + `httpx` 并发请求 Ollama；`subprocess` 调用 `git clone/pull` |
| **测试与质量** | `pytest`；CI 使用 **Ruff** 检查与格式化 |
| **容器** | `Dockerfile`（slim Python）；`docker-compose.yml` 编排 Ollama + 构建索引并启动 MCP |

## 为什么选择 mcp-rag？

| | mcp-rag | LangChain / LlamaIndex 等 | 云端 RAG |
|---|---|---|---|
| **依赖** | 少量 Python 包 + Ollama | 依赖链较长 | 账号、密钥、计费 |
| **基础设施** | 单文件 SQLite | 常需独立向量库 | 托管服务 |
| **隐私** | 可完全本地 | 视选型而定 | 数据出网 |
| **MCP** | 原生 MCP 服务 | 常需适配层 | 常需适配层 |
| **配置** | 一份 JSON 驱动工具名、描述、数据源 | 多写代码或链式配置 | 控制台 + 代码 |

## 快速开始

```bash
git clone https://github.com/JMRussas/mcp-rag.git
cd mcp-rag
pip install -r requirements.txt

# 一次性拉取嵌入模型
ollama pull nomic-embed-text

cp config.example.json config.json
# 编辑 config.json：仓库路径、分块类型、source_tag 等

python pipeline.py rebuild

# 在 Claude Code 中注册（路径按本机修改）
claude mcp add my-project-rag -s user -- python /path/to/mcp-rag/server.py
```

### Docker

将 `config.json` 里的 `ollama.host` 设为 `http://ollama:11434`，然后：

```bash
cp config.example.json config.json
# 编辑 config.json
docker compose up --build
```

Compose 会等待 Ollama、拉取模型、执行 `pipeline.py rebuild` 再启动 `server.py`。

## 架构说明

- **流水线**：按配置选择分块器 → 写入 `data/chunks.jsonl` → 调用 Ollama 写入 SQLite（支持临时库再交换，便于服务不停机重建）。
- **MCP 服务**：启动时把嵌入载入内存中的 numpy 矩阵；语义检索用归一化向量的点积；查找工具侧有精确名、`LIKE`、FTS5 等分层回退。工具名称与描述来自配置，而非写死在代码里。
- **数据源**：除本地/Git 仓库外，还支持 `db_sources` 从其它 SQLite 用 SQL 查询拉取文本列映射为统一 chunk 格式。

## 内置分块器

| `type` | 适用 | 策略简述 |
|--------|------|----------|
| `python` | `.py` | AST：顶层类/函数成块，保留 import 上下文 |
| `csharp` | `.cs` | 大括号深度：按类型边界分块 |
| `digest` | `.digest` | 嵌套模块路径解析 |
| `markdown` | `.md` | 按标题（h1–h3）切分，可去掉 YAML front matter |
| `code` | 任意文本 | 整文件一块；可检测二进制；可按目录推导 category |

自定义分块器：继承 `chunkers.base.BaseChunker`，在模块内 `register_chunker("name", Class)`，并在 `chunkers/__init__.py` 中导入该模块。

## 流水线命令

```bash
python pipeline.py clone      # 克隆/更新配置里带 url 的仓库
python pipeline.py chunk      # 分块 → data/chunks.jsonl
python pipeline.py embed      # 嵌入 → SQLite
python pipeline.py rebuild    # 依次执行 clone + chunk + embed
python pipeline.py stats      # 打印库统计
python pipeline.py verify     # 按 config 中 verify.queries 做检索质量检查
python pipeline.py stale      # 检查本地/上游是否有过期块
python pipeline.py freshness  # 统一新鲜度报告（索引时间、模型、来源等）
python pipeline.py ingest     # 从 ingest 文件增量写入新块
python pipeline.py gotcha <chunk_id> "提示文本"   # 为某块附加 gotcha 标注
```

## 配置要点

- `mcp`：`server_name`、`search_tool` / `lookup_tool` 的 `name` 与 `description`（展示给模型）。
- `ollama`：`host`、`embed_model`、`embed_timeout`。
- `database`：SQLite 路径。
- `search`：`default_top_k`、`max_top_k`、`embed_dimensions`、`min_score`、可选 `hybrid`、`retrieval_depth`、`rrf_k`、`confidence` 等。
- `reranker`：`enabled`、`model`、`backend`（如 `onnx`）。
- `sources`：`repos_dir`、`chunks_path`、`ingest_path`。
- `pipeline`：并发、批大小、`max_embed_chars` 等。
- `repos`：本地 `path` 或 `url` + `type` + `source_tag` 等。
- `db_sources`：外部 SQLite + `query` 与列映射。

完整示例见仓库内 `config.example.json` 与 `examples/`。

## 目录结构

```
mcp-rag/
├── server.py              MCP 服务（检索 + 查找）
├── pipeline.py            CLI 流水线
├── reranker.py            可选 CrossEncoder 重排序
├── config.example.json
├── chunkers/              分块器与注册表
├── tests/                 pytest
├── examples/              示例配置
├── Dockerfile
├── docker-compose.yml
└── .github/workflows/     CI（ruff + pytest）
```

## 开发与测试

```bash
pip install -r requirements.txt
ruff check .
ruff format --check .
pytest tests/ -v
```

## 局限说明

- 启动时加载全部嵌入到内存，规模很大时需注意内存（文档中常提约数万级 chunk 量级为经验值）。
- 重建索引以全量流程为主；`ingest` 等用于增量场景需按文档理解语义。
- 分块基于 AST/启发式解析，不是语言服务器级精度。
- 嵌入依赖你部署的 Ollama（或兼容 API）实例。

## 许可证

MIT

---

[English README](README.md)
