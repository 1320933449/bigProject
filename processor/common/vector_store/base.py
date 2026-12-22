"""向量存储适配层抽象接口（VectorStore）。

业务代码只依赖本接口，不直接调用 tcvectordb / pymilvus；
当前默认实现为 MilvusStore（PRD v0.15，腾讯云 CVM 自建 Milvus）；TencentVectorDBStore 保留为后期可选（D11）。
"""
from __future__ import annotations  # 延迟解析类型注解

import hashlib  # 标准库哈希（生成确定性 chunk 主键）
from abc import ABC, abstractmethod  # 抽象基类工具
from typing import Any, Optional  # 类型注解

from processor.common.schemas import Chunk, IndexMeta, RetrievalHit, UserContext  # 公共数据结构


class VectorStoreError(Exception):  # 向量库异常基类（携带错误码，供上层转 KBError）
    def __init__(self, code: str, message: str):  # 构造：错误码 + 中文消息
        super().__init__(message)  # 保存消息
        self.code = code  # 机器可读错误码（如 RETRIEVAL_UNAVAILABLE / KB_EMPTY）
        self.message = message  # 中文说明


class VectorStore(ABC):  # 向量存储统一接口（D11）
    kind: str = ""  # 实现标识：tencent_vectordb / milvus（用于生成对应过滤表达式）
    collection: str = ""  # 集合名

    # ---------- 集合与元数据 ----------
    @abstractmethod
    def ensure_collection(self, meta: IndexMeta) -> None:  # 确保集合存在且字段/索引与 meta 一致
        raise NotImplementedError  # 由子类实现

    @abstractmethod
    def ping(self) -> bool:  # 连通性检查（doctor 用）
        raise NotImplementedError  # 由子类实现

    # ---------- 写入与版本切换 ----------
    @abstractmethod
    def upsert_rows(self, chunks: list[Chunk], dense: list[list[float]], sparse: list[dict[int, float]]) -> int:  # 按 chunk_id 幂等写入/覆盖
        raise NotImplementedError  # 由子类实现

    @abstractmethod
    def delete_doc(self, doc_id: str, keep_version: Optional[str] = None) -> int:  # 删除指定文档的 chunk；keep_version 非空时保留该版本
        raise NotImplementedError  # 由子类实现

    def archive_doc(self, doc_id: str, keep_version: Optional[str] = None) -> int:  # 把指定文档旧版 active chunk 置为 archived（归档保留，不删除）
        raise VectorStoreError("RETRIEVAL_UNAVAILABLE", "当前 VectorStore 实现不支持 archive_doc（历史版本归档）")  # 子类按需覆盖

    def delete_rows(self, filter_expr: str) -> int:  # 按过滤表达式删除行（清理残留 staging / 同版本旧 active，重复执行幂等）
        raise VectorStoreError("RETRIEVAL_UNAVAILABLE", "当前 VectorStore 实现不支持 delete_rows")  # 子类按需覆盖

    # ---------- 检索 ----------
    @abstractmethod
    def hybrid_search(self, dense: list[float], sparse: dict[int, float], filter_expr: str, *, top_k_dense: int, top_k_sparse: int, limit: int, weights: tuple[float, float]) -> list[RetrievalHit]:  # 单路：稠密+稀疏混合检索
        raise NotImplementedError  # 由子类实现

    @abstractmethod
    def dense_search(self, dense: list[float], filter_expr: str, *, limit: int) -> list[RetrievalHit]:  # 单路：仅稠密检索（ENABLE_SPARSE=false 时）
        raise NotImplementedError  # 由子类实现

    # ---------- 检视（inspect-index 用） ----------
    @abstractmethod
    def query_rows(self, filter_expr: str, output_fields: list[str], limit: int = 1000) -> list[dict[str, Any]]:  # 按标量条件查询记录（返回 dict 列表）
        raise NotImplementedError  # 由子类实现

    @abstractmethod
    def count(self, filter_expr: str) -> int:  # 按标量条件统计条数
        raise NotImplementedError  # 由子类实现

    def eq_expr(self, field: str, value: str) -> str:  # 生成“字段等于值”的过滤表达式（默认 Milvus 风格，子类可覆盖）
        escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')  # 转义反斜杠与双引号
        return f'{field} == "{escaped}"'  # Milvus 风格：双等号


def chunk_id_of(chunk: Chunk) -> int:  # 计算 chunk 的确定性 INT64 主键（D4：doc_id:version:index → 低 63 位 blake2b）
    raw = f"{chunk.doc_id}:{chunk.doc_version}:{chunk.index}".encode("utf-8")  # 组成确定性字符串
    digest = hashlib.blake2b(raw, digest_size=8).digest()  # 取 64 位 blake2b 摘要
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)  # 取低 63 位得到非负 INT64


def _opt_float(value: Any) -> Optional[float]:  # 把可空分数转成 float 或 None
    if value is None:  # 缺失分数
        return None  # 保持 None
    try:  # 尝试数值转换
        return float(value)  # 返回浮点分
    except Exception:  # 非数值
        return None  # 视为缺失


def hit_from_row(row: dict[str, Any], *, chunk_id_key: str = "chunk_id") -> RetrievalHit:  # 把（向量库返回的）行记录统一转成 RetrievalHit
    return RetrievalHit(  # 逐字段取值（缺失字段给安全默认值）
        chunk_id=row.get(chunk_id_key),  # 主键
        content=row.get("content", "") or "",  # 正文
        doc_id=row.get("doc_id", "") or "",  # 文档 ID
        file_title=row.get("file_title", "") or "",  # 文档标题
        doc_version=row.get("doc_version", "") or "",  # 版本
        page=int(row.get("page", 0) or 0),  # 起始页
        page_end=int(row.get("page_end", row.get("page", 0)) or 0),  # 结束页
        section_title=row.get("section_title", "") or "",  # 章节标题
        equipment_model=list(row.get("equipment_model", []) or []),  # 型号数组
        source_path=row.get("source_path", "") or "",  # 原 PDF 路径
        dense_score=_opt_float(row.get("dense_score")),  # 稠密分支得分（可选）
        sparse_score=_opt_float(row.get("sparse_score")),  # 稀疏分支得分（可选）
        hybrid_score=_opt_float(row.get("hybrid_score")),  # 路内融合得分（可选）
    )


__all__ = ["VectorStore", "VectorStoreError", "chunk_id_of", "hit_from_row"]  # 对外导出
