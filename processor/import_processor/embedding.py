"""文档向量化编排（import_processor/embedding.py，F3 / SPEC §5.3.1）。

- 向量化文本 = 「文档标题 + 章节标题 + 正文」；
- 稠密：腾讯云 Embedding API（1024 维）；稀疏：tcvdb-text BM25（encode_texts，文档侧）；
- 任何失败统一抛 KBError(EMBEDDING_UNAVAILABLE)。
"""
from __future__ import annotations  # 延迟类型解析

from processor.common.error_codes import EMBEDDING_UNAVAILABLE, KBError  # 统一错误
from processor.common.schemas import Chunk  # 切片结构
from utils.embedding_utils import EmbeddingUnavailable, embed_documents  # 向量化实现（腾讯云 API + BM25）


def chunk_to_text(chunk: Chunk) -> str:  # 拼接用于向量化的文本
    return f"{chunk.file_title}\n{chunk.section_title}\n{chunk.content}"  # 标题 + 章节 + 正文（SPEC 规定格式）


def embed_chunks(chunks: list[Chunk]) -> tuple[list[list[float]], list[dict[int, float]]]:  # 批量向量化切片，返回 (dense, sparse)
    texts = [chunk_to_text(c) for c in chunks]  # 组装待向量化文本列表
    try:  # 调用向量化并转换异常
        result = embed_documents(texts)  # 文档向量化（dense + sparse）
    except EmbeddingUnavailable as exc:  # 统一业务异常
        raise KBError(EMBEDDING_UNAVAILABLE, f"文档向量化失败：{exc}") from exc  # 携带错误码抛出
    dense = result.get("dense", [])  # 稠密向量列表
    sparse = result.get("sparse", [])  # 稀疏向量列表
    if len(dense) != len(chunks) or len(sparse) != len(chunks):  # 条数必须与切片数一致
        raise KBError(EMBEDDING_UNAVAILABLE, f"向量条数不符：chunks={len(chunks)}, dense={len(dense)}, sparse={len(sparse)}")  # 报错
    return dense, sparse  # 返回两部分向量


__all__ = ["chunk_to_text", "embed_chunks"]  # 对外导出
