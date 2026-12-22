"""Embedding 与 BM25 稀疏编码（embedding_utils）。

PRD v0.14：
- 稠密：腾讯云 Embedding API（OpenAI 兼容 POST {api_base}/embeddings，hunyuan-embedding 1024 维）；
- 稀疏：tcvdb-text BM25Encoder（默认中文词典）：文档 encode_texts / 查询 encode_queries，禁止混用；
- 不再使用本地 BGE-M3。
"""
from __future__ import annotations  # 延迟类型解析

from typing import Any  # 类型注解

import requests  # 调用 Embedding HTTP 接口

from config.embedding_config import embedding_config  # Embedding 配置


class EmbeddingUnavailable(RuntimeError):  # Embedding 或 BM25 不可用时抛出的统一异常
    def __init__(self, message: str):  # 构造：保存中文消息
        super().__init__(message)  # 交给基类

    code = "EMBEDDING_UNAVAILABLE"  # 统一错误码（上层映射为 E7 / 该文档失败）
    message = ""  # 占位（真实消息在实例属性里）


def _embed_dense(texts: list[str]) -> list[list[float]]:  # 调用腾讯云 Embedding API 获取稠密向量
    cfg = embedding_config  # 取配置
    if not cfg.api_key:  # 未配置 Key 时直接报错
        raise EmbeddingUnavailable("缺少 Embedding API Key（EMBEDDING_API_KEY / OPENAI_API_KEY）")  # 明确原因
    url = f"{cfg.api_base}/embeddings"  # OpenAI 兼容 embeddings 地址
    headers = {"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"}  # 鉴权与内容类型
    vectors: list[list[float]] = []  # 收集结果
    batch_size = max(1, int(cfg.batch_size))  # 批大小（至少 1）
    for start in range(0, len(texts), batch_size):  # 按批遍历
        batch = texts[start:start + batch_size]  # 当前批文本
        try:  # 先整批请求
            data = _post_embeddings(url, headers, batch, cfg.timeout)  # 发送请求
        except Exception:  # 整批失败：退化为逐条重试 1 次（SPEC：单批失败重试 1 次）
            data = []  # 清空，准备逐条
            for text in batch:  # 逐条尝试
                data.extend(_post_embeddings(url, headers, [text], cfg.timeout))  # 单条请求，失败直接抛 EmbeddingUnavailable
        vectors.extend(data)  # 合并结果
    _validate_dense(vectors, len(texts), cfg.dim)  # 校验条数与维度
    return vectors  # 返回稠密向量列表


def _post_embeddings(url: str, headers: dict, batch: list[str], timeout: float) -> list[list[float]]:  # 单次 HTTP 调用并解析向量
    try:  # 捕获网络与解析异常
        resp = requests.post(url, headers=headers, json={"model": embedding_config.model, "input": batch}, timeout=timeout)  # 发起请求
        resp.raise_for_status()  # 非 2xx 抛异常
        payload: dict[str, Any] = resp.json()  # 解析响应 JSON
        items = sorted(payload.get("data", []), key=lambda d: d.get("index", 0))  # 按 index 排序（OpenAI 兼容格式）
        return [list(map(float, it["embedding"])) for it in items]  # 取出向量并转 float
    except Exception as exc:  # 任何失败
        raise EmbeddingUnavailable(f"腾讯云 Embedding API 调用失败：{exc}") from exc  # 转成统一异常


def _validate_dense(vectors: list[list[float]], expected_n: int, dim: int) -> None:  # 校验稠密向量条数与维度
    if len(vectors) != expected_n:  # 条数不符
        raise EmbeddingUnavailable(f"Embedding 返回条数不符：期望 {expected_n}，实际 {len(vectors)}")  # 报错
    for vec in vectors:  # 逐条检查维度
        if len(vec) != dim:  # 维度不符
            raise EmbeddingUnavailable(f"Embedding 维度不符：期望 {dim}，实际 {len(vec)}")  # 报错


# ==================== BM25 稀疏编码（tcvdb-text，懒加载） ====================
_bm25_encoder: Any = None  # 进程级 BM25Encoder 单例


def get_bm25_encoder() -> Any:  # 获取 BM25 编码器（首次调用时加载中文默认词典）
    global _bm25_encoder  # 允许修改单例
    if _bm25_encoder is None:  # 尚未加载
        try:  # 延迟导入 tcvdb_text（未安装时给出清晰指引）
            from tcvdb_text.encoder.bm25 import BM25Encoder  # 腾讯云官方 BM25 工具包
        except Exception as exc:  # 未安装
            raise EmbeddingUnavailable(f"tcvdb-text 未安装或不可用：{exc}") from exc  # 转统一异常
        _bm25_encoder = BM25Encoder.default(embedding_config.bm25_lang)  # 中文默认词典
    return _bm25_encoder  # 返回单例


def _normalize_sparse(raw: Any) -> list[dict[int, float]]:  # 把 tcvdb-text 返回的稀疏结果统一成 list[dict[int, float]]
    result: list[dict[int, float]] = []  # 结果列表
    for item in raw:  # 逐个文本的结果
        if isinstance(item, dict):  # 已经是 {tokenId: weight}
            result.append({int(k): float(v) for k, v in item.items() if int(k) >= 0 and float(v) > 0})  # 键转 int、值转 float；过滤非正权重（Milvus 稀疏向量不接受负数）
        elif isinstance(item, (list, tuple)):  # 可能是 [(tokenId, weight), ...]
            result.append({int(k): float(v) for k, v in item if int(k) >= 0 and float(v) > 0})  # 转成字典并过滤非正权重
        else:  # 未知结构
            raise EmbeddingUnavailable(f"BM25 返回结构无法识别：{type(item)}")  # 报错
    return result  # 返回统一结构


def encode_sparse_texts(texts: list[str]) -> list[dict[int, float]]:  # 文档侧 BM25 编码（写库时用 encode_texts）
    try:  # 编码失败转统一异常
        raw = get_bm25_encoder().encode_texts(list(texts))  # 文档编码（禁止与 encode_queries 混用）
        return _normalize_sparse(raw)  # 规范化输出
    except EmbeddingUnavailable:  # 已是统一异常则透传
        raise  # 直接抛
    except Exception as exc:  # 其他异常
        raise EmbeddingUnavailable(f"BM25 encode_texts 失败：{exc}") from exc  # 转统一异常


def encode_sparse_query(text: str) -> dict[int, float]:  # 查询侧 BM25 编码（检索时用 encode_queries）
    try:  # 编码失败转统一异常
        raw = get_bm25_encoder().encode_queries([text])  # 查询编码（禁止与 encode_texts 混用）
        return _normalize_sparse(raw)[0]  # 取唯一一条
    except EmbeddingUnavailable:  # 已是统一异常则透传
        raise  # 直接抛
    except Exception as exc:  # 其他异常
        raise EmbeddingUnavailable(f"BM25 encode_queries 失败：{exc}") from exc  # 转统一异常


# ==================== 对外的组合接口（SPEC §5.3.1） ====================
def embed_documents(texts: list[str]) -> dict[str, list]:  # 文档向量化：返回 {"dense": [...], "sparse": [...]}
    if not texts:  # 空列表
        return {"dense": [], "sparse": []}  # 直接返回空
    dense = _embed_dense(texts)  # 腾讯云 Embedding API 稠密向量
    sparse = encode_sparse_texts(texts) if embedding_config.bm25_lang else [{} for _ in texts]  # tcvdb-text BM25 稀疏向量
    return {"dense": dense, "sparse": sparse}  # 返回两部分


def embed_query(text: str) -> dict[str, list]:  # 查询向量化：返回单条 {"dense": [vec], "sparse": [dict]}
    dense = _embed_dense([text])  # 查询稠密向量
    sparse = encode_sparse_query(text)  # 查询稀疏向量（encode_queries）
    return {"dense": dense, "sparse": [sparse]}  # 包装成与文档一致的列表结构


def generate_embeddings(texts: list[str]) -> dict[str, list]:  # 兼容骨架旧函数名（内部转调 embed_documents）
    return embed_documents(texts)  # 旧节点若被引用仍可工作


__all__ = [  # 对外导出
    "EmbeddingUnavailable", "embed_documents", "embed_query", "generate_embeddings",
    "encode_sparse_texts", "encode_sparse_query", "get_bm25_encoder",
]
