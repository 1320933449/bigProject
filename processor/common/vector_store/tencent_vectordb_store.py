"""腾讯云向量数据库 VectorDB 实现（默认 VectorStore，D11）。

依赖 tcvectordb（腾讯云向量数据库 Python SDK，待装）。
注意：具体 SDK 方法名/参数需在 T1.3 用真实实例按已安装版本校对；本文件按官方“集合 + 混合检索”概念实现。
"""
from __future__ import annotations  # 延迟类型解析

import json  # 拼接 JSON 字段（数组过滤场景由 acl_expr 生成表达式）
from typing import Any, Optional  # 类型注解

from config.vector_store_config import vector_store_config  # VectorDB 连接配置
from processor.common.constants import STORE_TENCENT_VECTORDB  # 实现标识
from processor.common.schemas import Chunk, IndexMeta, RetrievalHit  # 公共数据结构
from processor.common.vector_store.base import VectorStore, VectorStoreError, hit_from_row  # 基类与转换工具


class TencentVectorDBStore(VectorStore):  # 腾讯云 VectorDB 适配实现
    kind = STORE_TENCENT_VECTORDB  # 标识：tencent_vectordb（acl_expr 按此生成过滤表达式）

    def __init__(self) -> None:  # 构造：读取配置并延迟连接
        cfg = vector_store_config  # 取全局配置
        self.collection = cfg.collection  # 集合名（kb_chunks_v2）
        self._cfg = cfg  # 保存配置供后续使用
        self._client: Any = None  # SDK 客户端（懒加载）
        self._coll: Any = None  # 集合句柄（懒加载）

    # ---------- 连接与集合 ----------
    def _connect(self) -> None:  # 延迟创建 SDK 客户端与集合句柄
        if self._coll is not None:  # 已连接则直接复用
            return  # 无需重复连接
        try:  # 延迟导入，避免未安装 SDK 时影响其他模块导入
            from tcvectordb import VectorDBClient  # 腾讯云向量数据库客户端
        except Exception as exc:  # 未安装 SDK 时给出明确指引
            raise VectorStoreError("RETRIEVAL_UNAVAILABLE", f"tcvectordb 未安装或不可用：{exc}") from exc  # 转成统一错误
        if not self._cfg.vectordb_url or not self._cfg.vectordb_key:  # 缺少连接配置时
            raise VectorStoreError("RETRIEVAL_UNAVAILABLE", "缺少 VECTORDB_URL / VECTORDB_KEY 配置")  # 明确报错
        self._client = VectorDBClient(  # 创建客户端（URL、用户名、Key 来自控制台）
            url=self._cfg.vectordb_url,  # 实例访问地址
            username=self._cfg.vectordb_username,  # 用户名
            key=self._cfg.vectordb_key,  # 访问密钥
        )
        self._coll = self._client.database(self._cfg.vectordb_database).collection(self.collection)  # 取库与集合句柄

    def ensure_collection(self, meta: IndexMeta) -> None:  # 确保集合存在（字段/索引定义见 SPEC §5.3.2）
        self._connect()  # 先建立连接
        try:  # 检查集合是否存在
            self._client.database(self._cfg.vectordb_database).describe_collection(self.collection)  # 已存在则返回
            return  # 集合已存在，无需重建
        except Exception:  # 不存在时创建
            pass  # 继续走创建流程
        # 说明：以下建表对象使用 tcvectordb 的 Index/Field 模型；T1.3 需按实际 SDK 版本校对参数名
        try:  # 延迟导入集合定义模型
            from tcvectordb.model.enum import FieldType, IndexType, MetricType  # 字段/索引类型枚举
            from tcvectordb.model.index import (  # 索引与字段定义
                FilterIndex, Index, SparseIndex, VectorIndex,
            )
        except Exception as exc:  # SDK 结构不符时给出明确错误
            raise VectorStoreError("RETRIEVAL_UNAVAILABLE", f"tcvectordb 模型导入失败：{exc}") from exc  # 转统一错误
        index = Index(  # 构建集合索引与字段定义
            FilterIndex(name="chunk_id", field_type=FieldType.Int64, index_type=IndexType.PRIMARY_KEY),  # 主键（显式 INT64）
            FilterIndex(name="doc_id", field_type=FieldType.String, index_type=IndexType.FILTER),  # 文档 ID 过滤索引
            FilterIndex(name="doc_version", field_type=FieldType.String, index_type=IndexType.FILTER),  # 版本过滤索引
            FilterIndex(name="status", field_type=FieldType.String, index_type=IndexType.FILTER),  # 状态过滤索引
            VectorIndex(name="dense_vector", dimension=meta.embedding_dim, index_type=IndexType.HNSW, metric_type=MetricType.COSINE),  # 稠密向量索引
            SparseIndex(name="sparse_vector", index_type=IndexType.SPARSE_INVERTED, metric_type=MetricType.IP),  # 稀疏向量索引
        )
        self._client.database(self._cfg.vectordb_database).create_collection(  # 在指定数据库下创建集合
            name=self.collection,  # 集合名
            shardNum=1,  # 单分片（小规模足够）
            replicasNum=1,  # 单副本
            index=index,  # 上面的字段/索引定义
            description="封测企业内部知识库切片（schema v2）",  # 集合说明
        )

    def ping(self) -> bool:  # 连通性检查（doctor 用）
        try:  # 尝试连接并读取集合信息
            self._connect()  # 建立连接
            self._client.database(self._cfg.vectordb_database).describe_collection(self.collection)  # 读取集合信息
            return True  # 成功即 up
        except Exception:  # 任何异常都视为 down
            return False  # doctor 会标记 down

    # ---------- 写入与版本切换 ----------
    def upsert_rows(self, chunks: list[Chunk], dense: list[list[float]], sparse: list[dict[int, float]]) -> int:  # 按 chunk_id 幂等 upsert
        self._connect()  # 确保已连接
        from tcvectordb.model.document import Document  # 延迟导入文档模型
        docs = []  # 待写入的文档列表
        for chunk, dv, sv in zip(chunks, dense, sparse):  # 逐个 chunk 组装 Document
            docs.append(Document(  # 一行切片 = 一个 Document
                id=chunk_id_of(chunk),  # 显式 INT64 主键（确定性生成，D4）
                content=chunk.content,  # 正文
                dense_vector=dv,  # 稠密向量（1024 维）
                sparse_vector=[(int(k), float(v)) for k, v in sv.items()],  # 稀疏向量：[[tokenId, weight], ...]
                doc_id=chunk.doc_id,  # 文档 ID
                file_title=chunk.file_title,  # 文档标题
                doc_version=chunk.doc_version,  # 版本号
                status=chunk.status,  # staging / active
                effective_date=chunk.effective_date,  # 生效日期
                page=chunk.page,  # 起始页
                page_end=chunk.page_end,  # 结束页
                section_title=chunk.section_title,  # 章节标题
                parent_title=chunk.parent_title,  # 上级标题
                part=chunk.part,  # 章节内序号
                equipment_model=list(chunk.equipment_model),  # 型号数组
                department=chunk.department,  # 责任部门
                acl_roles=list(chunk.acl_roles),  # 角色 ACL 数组
                acl_departments=list(chunk.acl_departments),  # 部门 ACL 数组
                chunk_strategy=chunk.chunk_strategy,  # 切片策略
                source_path=chunk.source_path,  # 原 PDF 路径
            ))
        self._coll.upsert(documents=docs)  # 按主键 upsert（重复导入幂等）
        return len(docs)  # 返回写入条数

    def delete_doc(self, doc_id: str, keep_version: Optional[str] = None) -> int:  # 删除某文档的 chunk（可保留指定版本）
        self._connect()  # 确保已连接
        expr = f'doc_id = "{_esc(doc_id)}"'  # 基础过滤：文档 ID 相等（字符串需转义）
        if keep_version is not None:  # 需要保留指定版本时
            expr = f'{expr} and doc_version != "{_esc(keep_version)}"'  # 追加版本不等条件
        res = self._coll.delete(filter=expr)  # 按过滤表达式删除
        return int(getattr(res, "deleted_count", 0) or 0)  # 返回删除条数（字段名以 SDK 为准）

    # ---------- 检索 ----------
    def _to_filter(self, filter_expr: str):  # 把过滤表达式字符串转成 SDK 可接受的 Filter 对象
        try:  # tcvectordb 的 Filter 接受表达式字符串
            from tcvectordb.model.document import Filter  # 延迟导入过滤对象
            return Filter(filter_expr)  # 包装成 Filter
        except Exception:  # 某些版本直接用字符串
            return filter_expr  # 回退为原始字符串

    def hybrid_search(self, dense: list[float], sparse: dict[int, float], filter_expr: str, *, top_k_dense: int, top_k_sparse: int, limit: int, weights: tuple[float, float]) -> list[RetrievalHit]:  # 稠密+稀疏混合检索
        self._connect()  # 确保已连接
        try:  # 延迟导入混合检索需要的 Rerank 策略对象
            from tcvectordb.model.enum import AnnSearchType  # noqa: F401  # 预留（不同版本可能需要）
            from tcvectordb.rerank import WeightedRerank  # 加权融合（dense/sparse 权重）
        except Exception as exc:  # 导入失败时给出明确错误
            raise VectorStoreError("RETRIEVAL_UNAVAILABLE", f"tcvectordb rerank 模型导入失败：{exc}") from exc  # 转统一错误
        ann = [  # 稠密路（ann）参数列表
            {"field_name": "dense_vector", "data": [dense], "limit": top_k_dense},  # 稠密向量查询
        ]
        match = [  # 稀疏路（match）参数列表
            {"field_name": "sparse_vector", "data": [(int(k), float(v)) for k, v in sparse.items()], "limit": top_k_sparse},  # 稀疏向量查询
        ]
        rerank = WeightedRerank(field_list=["dense_vector", "sparse_vector"], weight=[weights[0], weights[1]])  # 权重 0.8 / 0.2
        res = self._coll.hybrid_search(  # 执行混合检索（过滤表达式随查询前置生效）
            ann_param=ann,  # 稠密路参数
            match=match,  # 稀疏路参数
            rerank=rerank,  # 路内融合策略
            limit=limit,  # 返回条数
            filter=self._to_filter(filter_expr),  # 标量过滤（status/ACL/型号）
            output_fields=["*"],  # 返回全部标量字段
        )
        return self._rows_to_hits(res)  # 统一转换为 RetrievalHit 列表

    def dense_search(self, dense: list[float], filter_expr: str, *, limit: int) -> list[RetrievalHit]:  # 仅稠密检索（关闭稀疏时）
        self._connect()  # 确保已连接
        res = self._coll.search(  # 执行纯向量检索
            vectors=[dense],  # 查询向量
            filter=self._to_filter(filter_expr),  # 标量过滤
            limit=limit,  # 返回条数
            fields=["*"],  # 需要的标量字段
            index_name="dense_vector",  # 使用稠密索引
        )
        return self._rows_to_hits(res)  # 统一转换为 RetrievalHit 列表

    @staticmethod  # 静态方法：把 SDK 返回结果摊平成行列表
    def _rows_to_hits(res: Any) -> list[RetrievalHit]:  # 兼容不同版本返回结构
        rows: list[Any] = []  # 收集行对象
        if isinstance(res, list):  # 返回结果是列表（单查询）
            if res and isinstance(res[0], list):  # 列表套列表（多查询）
                rows = res[0]  # 取第一组
            else:  # 直接是行列表
                rows = res  # 原样使用
        hits: list[RetrievalHit] = []  # 结果列表
        for item in rows:  # 逐条转换
            data = dict(getattr(item, "fields", None) or getattr(item, "document", None) or item)  # 取出字段字典
            if "id" in data and "chunk_id" not in data:  # SDK 用 id 表示主键时
                data["chunk_id"] = data["id"]  # 统一成 chunk_id
            data.setdefault("hybrid_score", getattr(item, "score", None))  # 记录融合分（如有）
            hits.append(hit_from_row(data))  # 转成统一结果对象
        return hits  # 返回结果列表

    # ---------- 检视 ----------
    def query_rows(self, filter_expr: str, output_fields: list[str], limit: int = 1000) -> list[dict[str, Any]]:  # 按标量条件查记录
        self._connect()  # 确保已连接
        res = self._coll.query(  # 调用标量查询
            filter=self._to_filter(filter_expr),  # 过滤条件
            limit=limit,  # 上限
            output_fields=output_fields,  # 需要的字段
        )
        out: list[dict[str, Any]] = []  # 结果列表
        for item in res if isinstance(res, list) else []:  # 逐行转换
            data = dict(getattr(item, "fields", None) or item)  # 取字段字典
            if "id" in data and "chunk_id" not in data:  # 统一主键字段名
                data["chunk_id"] = data["id"]  # 别名
            out.append(data)  # 收集
        return out  # 返回记录

    def count(self, filter_expr: str) -> int:  # 按标量条件统计条数
        self._connect()  # 确保已连接
        res = self._coll.query(filter=self._to_filter(filter_expr), limit=100000, output_fields=["chunk_id"])  # 取全部主键
        return len(res) if isinstance(res, list) else 0  # 行数即条数

    def eq_expr(self, field: str, value: str) -> str:  # VectorDB 风格过滤表达式：field = "value"（单等号）
        return f'{field} = "{_esc(value)}"'  # 字符串转义后拼接


def chunk_id_of(chunk: Chunk) -> int:  # 计算 chunk 的确定性 INT64 主键（D4）
    import hashlib  # 标准库哈希（延迟导入保持顶部简洁）
    raw = f"{chunk.doc_id}:{chunk.doc_version}:{chunk.index}".encode("utf-8")  # 组成确定性字符串
    digest = hashlib.blake2b(raw, digest_size=8).digest()  # 取 64 位 blake2b 摘要
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)  # 取低 63 位得到非负 INT64


def _esc(value: str) -> str:  # 过滤表达式字符串转义（避免引号破坏语法）
    return str(value).replace("\\", "\\\\").replace('"', '\\"')  # 转义反斜杠与双引号


__all__ = ["TencentVectorDBStore", "chunk_id_of"]  # 对外导出
