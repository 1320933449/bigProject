"""回退向量库实现：MilvusStore（仅 VECTOR_STORE=milvus 时启用，D11）。

本期默认走腾讯云 VectorDB；按约定 MilvusStore 回退实现暂缓，
待 T1.3 在真实 VectorDB 上验证“数组 ACL/型号过滤 + hybrid_search”不通过时再补齐。
"""
from __future__ import annotations  # 延迟类型解析

from typing import Any, Optional  # 类型注解

from processor.common.constants import STORE_MILVUS  # 实现标识
from processor.common.schemas import Chunk, IndexMeta, RetrievalHit  # 公共数据结构
from processor.common.vector_store.base import VectorStore, VectorStoreError  # 基类与异常


class MilvusStore(VectorStore):  # Milvus 回退实现（占位）
    kind = STORE_MILVUS  # 标识：milvus（acl_expr 按 Milvus 语法生成 ARRAY_CONTAINS 表达式）

    def __init__(self, collection: str = "kb_chunks_v2") -> None:  # 构造：记录集合名
        self.collection = collection  # 集合名（与 VectorDB 保持一致）
        raise VectorStoreError(  # 直接抛出明确指引：本期未启用回退实现
            "RETRIEVAL_UNAVAILABLE",  # 统一错误码
            "MilvusStore 回退实现暂缓：默认使用腾讯云 VectorDB；仅当 T1.3 验证数组 ACL 过滤不通过时，按 VECTOR_STORE=milvus 启用并补齐本实现",  # 说明
        )

    def ensure_collection(self, meta: IndexMeta) -> None:  # 占位：确保集合存在
        raise NotImplementedError  # 未实现

    def ping(self) -> bool:  # 占位：连通性检查
        raise NotImplementedError  # 未实现

    def upsert_rows(self, chunks: list[Chunk], dense: list[list[float]], sparse: list[dict[int, float]]) -> int:  # 占位：写入
        raise NotImplementedError  # 未实现

    def delete_doc(self, doc_id: str, keep_version: Optional[str] = None) -> int:  # 占位：删除
        raise NotImplementedError  # 未实现

    def hybrid_search(self, dense: list[float], sparse: dict[int, float], filter_expr: str, *, top_k_dense: int, top_k_sparse: int, limit: int, weights: tuple[float, float]) -> list[RetrievalHit]:  # 占位：混合检索
        raise NotImplementedError  # 未实现

    def dense_search(self, dense: list[float], filter_expr: str, *, limit: int) -> list[RetrievalHit]:  # 占位：稠密检索
        raise NotImplementedError  # 未实现

    def query_rows(self, filter_expr: str, output_fields: list[str], limit: int = 1000) -> list[dict[str, Any]]:  # 占位：标量查询
        raise NotImplementedError  # 未实现

    def count(self, filter_expr: str) -> int:  # 占位：计数
        raise NotImplementedError  # 未实现


__all__ = ["MilvusStore"]  # 对外导出
