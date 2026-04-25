#!/usr/bin/env python3  # 声明脚本解释器，类似 Unix 下可执行入口。
"""Simple RAG demo for cabinet sizing rules.  # 模块说明：这是一个针对柜体规则的最小 RAG 示例。

What this script does:  # 下面解释脚本会做什么。
1) Build a tiny knowledge base from predefined domain rules.  # 第1步：从预设规则构建知识库（类似 Java 里准备初始化数据）。
2) Generate embeddings with Ollama.  # 第2步：调用 Ollama 做向量化。
3) Store vectors + text in SQLite.  # 第3步：把文本和向量一起存进 SQLite。
4) Retrieve by semantic similarity.  # 第4步：按语义相似度检索。

Run:  # 运行方式说明。
  python rag.py build  # 构建向量库命令。
  python rag.py search "侧立柱"  # 查询命令示例。
"""  # 文档字符串结束。

from __future__ import annotations  # 推迟类型注解求值，类似 Java 编译期类型信息解耦。

import argparse  # 命令行参数解析库，类似 Java 的 picocli/jcommander。
import json  # JSON 编解码，用于 metadata 序列化。
import sqlite3  # SQLite 数据库驱动，类似 JDBC 的 sqlite 方言。
import struct  # 二进制打包/解包，向量 BLOB 存储要用。
import hashlib  # 哈希函数，用于离线文本向量化（不依赖外部服务）。
import logging  # 日志输出，用于提示 reranker 状态。
from pathlib import Path  # 面向对象路径 API，类似 Java NIO Path。

import numpy as np  # 数值计算库，用于向量和点积。

DB_PATH = Path("data/rag_rules.db")  # 数据库文件路径。
TABLE_NAME = "rules"  # 表名常量。
DOC_PREFIX = "search_document: "  # 文档向量前缀（与模型约定保持一致）。
QUERY_PREFIX = "search_query: "  # 查询向量前缀（与模型约定保持一致）。
EMBED_DIM = 256  # 离线 embedding 维度（固定长度，足够演示检索）。

log = logging.getLogger("rag-demo")  # 模块级 logger。


KNOWLEDGE_CHUNKS = [  # 知识块列表，等价于一组待入库文档。
    {  # 知识块1开始。
        "id": "equal_split_width_height",  # 唯一ID，建议稳定不变。
        "title": "均分情况（宽高同逻辑）",  # 标题字段，展示友好。
        "text": (  # 正文文本开始（多行字符串拼接）。
            "门板宽度 = [宽(W) - 侧板厚度*2 - 工艺缝宽度3mm*工艺缝条数] / 均分个数。\n"  # 规则描述第1句。
            "若计算门板宽度刚好等于标准尺寸，直接使用该值；\n"  # 规则描述第2句。
            "若不等于标准尺寸，取临近标准值（可向上或向下），"  # 规则描述第3句前半。
            "并据此调整整体柜体宽度，最终宽度 = 最终门板取值 + 侧板厚度 + 工艺缝厚度。"  # 规则描述第3句后半。
        ),  # text 字段结束。
    },  # 知识块1结束。
    {  # 知识块2开始。
        "id": "non_equal_split_width_height",  # 唯一ID。
        "title": "非均分情况（宽高同逻辑）",  # 标题。
        "text": (  # 正文开始。
            "场景：两侧柜门宽度相同，中间抽屉宽度大于柜门宽度（抽屉比例 > 门比例）。\n"  # 场景说明。
            "门板宽度 = [宽(W) - 侧板厚度*2 + 工艺缝宽度3mm*工艺缝条数] / 纵向列数，之后向下取最邻近标准值；"  # 门板计算。
            "若抽屉比例 < 门比例，则门板向上取最邻近标准值。\n"  # 反向策略。
            "抽屉宽度 = [整体柜子宽度 - 侧板厚度*2 - 工艺缝宽度3mm*工艺缝条数 - 所有门宽度]，"  # 抽屉宽度公式。
            "再取抽屉最邻近标准值；若刚好等于标准值则直接使用；若落在两个标准值之间，可舍弃局部标准值。"  # 抽屉取值策略。
        ),  # text 字段结束。
    },  # 知识块2结束。
    {  # 知识块3开始。
        "id": "open_space_adjustment",  # 唯一ID。
        "title": "开放式空间尺寸调整",  # 标题。
        "text": (  # 正文开始。
            "输入深(D)*宽(W)*高(H)后，按标准化尺寸测算门板/抽板；"  # 开放空间计算前提。
            "开放式空间无侧板，因此门板、抽板需按实际结构进行调整。"  # 调整原则。
        ),  # text 字段结束。
    },  # 知识块3结束。
    {  # 知识块4开始。
        "id": "side_column_rule",  # 唯一ID（重点规则）。
        "title": "侧立柱规则（你希望召回的重点）",  # 标题。
        "text": (  # 正文开始。
            "侧立柱情况：宽(W)计算中，侧板厚度改为侧立柱厚度（直角或弧角侧立柱）。\n"  # 侧立柱总规则。
            "- 直脚侧立柱宽度 = 柱子宽度；\n"  # 直脚规则。
            "- 弧形侧立柱宽度 = R弧半径（R弧半径标准化要求见补充）。"  # 弧形规则。
        ),  # text 字段结束。
    },  # 知识块4结束。
    {  # 知识块5开始。
        "id": "non_side_column_rule",  # 唯一ID。
        "title": "非侧立柱规则",  # 标题。
        "text": "非侧立柱情况：两侧均为侧板，宽度按侧板宽度计算。",  # 正文单行。
    },  # 知识块5结束。
    {  # 知识块6开始。
        "id": "open_drawer_height_rule",  # 唯一ID。
        "title": "开放式抽屉的高度(H)计算",  # 标题。
        "text": (  # 正文开始。
            "开放式抽屉影响H计算：1/2个开放式抽屉对应1个层板；3个抽屉对应2个层板；N个抽屉(N>2)对应N-1层板。\n"  # 层板与抽屉关系。
            "整体H = 纵向门高度*门数 + 纵向抽屉高度*抽屉数 + 层板数*层板厚度 + 工艺缝宽度3mm*工艺缝条数 + 脚高。"  # 高度总公式。
        ),  # text 字段结束。
    },  # 知识块6结束。
    {  # 知识块7开始。
        "id": "foot_height_rule",  # 唯一ID。
        "title": "脚高规则",  # 标题。
        "text": "脚高默认：踢脚线、底座为5cm；其他脚暂默认15cm。",  # 正文单行。
    },  # 知识块7结束。
]  # 知识块数组结束。


def _embed_text(text: str) -> list[float]:  # 文本转向量函数（离线版，不需要部署 Ollama）。
    """Create a deterministic local embedding using hashed 2-gram features."""  # 函数说明。
    vec = np.zeros(EMBED_DIM, dtype=np.float32)  # 初始化全零向量。
    normalized = " ".join(text.lower().split())  # 统一大小写和空白，降低噪声。
    if len(normalized) < 2:  # 极短文本兜底处理。
        normalized = normalized + "_"  # 保证至少能产生一个 2-gram。

    for i in range(len(normalized) - 1):  # 遍历所有相邻双字符（2-gram）。
        gram = normalized[i : i + 2]  # 当前 2-gram。
        digest = hashlib.sha256(gram.encode("utf-8")).digest()  # 计算哈希。
        idx = int.from_bytes(digest[:4], "little") % EMBED_DIM  # 映射到向量槽位。
        vec[idx] += 1.0  # 词频累计。

    norm = np.linalg.norm(vec)  # L2 范数。
    if norm > 0:  # 防止除零。
        vec = vec / norm  # 归一化，便于点积当 cosine。
    return vec.tolist()  # 返回 list[float]，保持原调用方式不变。


def _to_blob(vec: np.ndarray) -> bytes:  # 向量转二进制函数，便于入 SQLite BLOB。
    return struct.pack(f"{len(vec)}f", *vec.astype(np.float32))  # 按 float32 连续打包。


def _from_blob(blob: bytes) -> np.ndarray:  # 二进制转回 numpy 向量。
    dims = len(blob) // 4  # float32 每个元素4字节，计算维度。
    return np.array(struct.unpack(f"{dims}f", blob), dtype=np.float32)  # 解包并转为 float32 数组。


def _cross_rerank(
    query: str,
    candidates: list[tuple[float, str, str, str]],
    model_name: str,
) -> list[tuple[float, str, str, str]]:
    """Use CrossEncoder to rerank candidates by query-doc relevance."""
    if not candidates:
        return candidates

    try:
        from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]
    except Exception:
        log.warning("rerank requested, but sentence-transformers is not installed; fallback to vector ranking")
        return candidates

    log.info(f"reranking {len(candidates)} candidates with model={model_name}")
    try:
        # Prefer ONNX when available (faster on many machines).
        model = CrossEncoder(model_name, backend="onnx")
    except Exception as e:
        # Graceful fallback: if ONNX deps are missing, use default backend.
        log.warning(f"ONNX backend unavailable ({e}); fallback to default backend")
        try:
            model = CrossEncoder(model_name)
        except Exception as e2:
            log.warning(f"reranker load failed ({e2}); fallback to vector ranking")
            return candidates

    pairs = [(query, c[3]) for c in candidates]
    scores = model.predict(pairs)

    rescored = []
    for cand, score in zip(candidates, scores):
        rescored.append((float(score), cand[1], cand[2], cand[3]))
    rescored.sort(key=lambda x: x[0], reverse=True)
    return rescored


def init_db(db_path: Path = DB_PATH):  # 初始化数据库结构。
    db_path.parent.mkdir(parents=True, exist_ok=True)  # 确保 data 目录存在。
    with sqlite3.connect(db_path) as conn:  # 打开数据库连接（自动创建文件）。
        conn.execute(  # 执行建表 SQL。
            f"""
            CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                embedding BLOB NOT NULL,
                metadata TEXT NOT NULL
            )
            """
        )  # execute 调用结束。
        conn.commit()  # 提交事务。


def build_knowledge_base(db_path: Path = DB_PATH):  # 构建向量知识库主流程。
    init_db(db_path)  # 先保证表结构存在。
    with sqlite3.connect(db_path) as conn:  # 打开数据库连接。
        conn.execute(f"DELETE FROM {TABLE_NAME}")  # 全量重建：先清空旧数据。
        for chunk in KNOWLEDGE_CHUNKS:  # 遍历每个知识块。
            raw = _embed_text(DOC_PREFIX + chunk["text"])  # 文本加文档前缀后做 embedding。
            vec = np.array(raw, dtype=np.float32)  # 列表转 numpy 向量。
            norm = np.linalg.norm(vec)  # 计算 L2 范数。
            if norm > 0:  # 避免除零。
                vec = vec / norm  # 归一化，后续点积可视为 cosine。

            conn.execute(  # 插入一条记录。
                f"""
                INSERT INTO {TABLE_NAME} (id, title, text, embedding, metadata)
                VALUES (?, ?, ?, ?, ?)
                """,
                (  # 参数元组开始。
                    chunk["id"],  # 写入 id。
                    chunk["title"],  # 写入 title。
                    chunk["text"],  # 写入 text。
                    _to_blob(vec),  # 向量转 BLOB 后写入 embedding。
                    json.dumps({"source": "cabinet_rules", "lang": "zh-CN"}, ensure_ascii=False),  # 写入 metadata JSON。
                ),  # 参数元组结束。
            )  # execute 结束。
        conn.commit()  # 提交所有插入。

    print(f"[build] done. chunks={len(KNOWLEDGE_CHUNKS)}, db={db_path}")  # 打印构建完成信息。


def search(
    query: str,
    top_k: int = 3,
    db_path: Path = DB_PATH,
    rerank: bool = False,
    recall_k: int = 10,
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
):  # 语义检索函数。
    with sqlite3.connect(db_path) as conn:  # 打开数据库连接。
        rows = conn.execute(f"SELECT id, title, text, embedding FROM {TABLE_NAME}").fetchall()  # 读取全部文档向量。
    if not rows:  # 若无数据。
        raise RuntimeError("数据库为空，请先执行: python rag.py build")  # 提示先建库。

    q_raw = _embed_text(QUERY_PREFIX + query)  # 查询文本加查询前缀再向量化。
    q_vec = np.array(q_raw, dtype=np.float32)  # 转为 numpy。
    q_norm = np.linalg.norm(q_vec)  # 计算查询向量范数。
    if q_norm > 0:  # 避免除零。
        q_vec = q_vec / q_norm  # 归一化查询向量。

    scored = []  # 用于保存 (分数, id, title, text)。
    for row in rows:  # 遍历每条文档记录。
        doc_vec = _from_blob(row[3])  # 反序列化文档向量。
        score = float(np.dot(q_vec, doc_vec))  # 归一化后点积即 cosine 相似度。
        scored.append((score, row[0], row[1], row[2]))  # 放入候选列表。

    scored.sort(key=lambda x: x[0], reverse=True)  # 按分数降序排序。
    pre_top = scored[: max(top_k, recall_k)]  # 先做向量召回（召回池）。
    final_ranked = _cross_rerank(query, pre_top, rerank_model) if rerank else pre_top  # 可选 rerank 精排。
    best = final_ranked[:top_k]  # 截取最终 Top-K。

    print(f"[search] query={query!r}, top_k={top_k}, rerank={rerank}, recall_k={max(top_k, recall_k)}")  # 打印查询参数。
    for i, (score, rid, title, text) in enumerate(best, start=1):  # 带序号输出结果。
        print(f"\n#{i} score={score:.4f} id={rid} title={title}")  # 输出结果头。
        print(text)  # 输出命中文本内容。


def main():  # 程序主入口函数。
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")  # 初始化日志格式。
    parser = argparse.ArgumentParser(description="Cabinet-rules RAG demo")  # 创建命令行解析器。
    sub = parser.add_subparsers(dest="cmd", required=True)  # 声明子命令集合（build/search）。

    sub.add_parser("build", help="Build vector knowledge base into SQLite")  # 注册 build 子命令。
    p_search = sub.add_parser("search", help="Search from vector knowledge base")  # 注册 search 子命令。
    p_search.add_argument("query", help="Search text, e.g. 侧立柱")  # search 的必填查询词参数。
    p_search.add_argument("--top-k", type=int, default=3)  # 可选 Top-K，默认3。
    p_search.add_argument("--rerank", action="store_true", help="Use cross-encoder reranking on recalled candidates")
    p_search.add_argument("--recall-k", type=int, default=10, help="Number of vector candidates before rerank")
    p_search.add_argument(
        "--rerank-model",
        default="cross-encoder/ms-marco-MiniLM-L6-v2",
        help="Cross-encoder model name for rerank",
    )

    args = parser.parse_args()  # 解析命令行参数。
    if args.cmd == "build":  # 分支1：build。
        build_knowledge_base()  # 执行构建。
    elif args.cmd == "search":  # 分支2：search。
        search(
            args.query,
            top_k=args.top_k,
            rerank=args.rerank,
            recall_k=args.recall_k,
            rerank_model=args.rerank_model,
        )  # 执行检索。


if __name__ == "__main__":  # 仅在脚本直接运行时执行。
    main()  # 调用主函数。
