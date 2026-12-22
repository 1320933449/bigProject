"""Milvus 向量库实现（milvus_store.py，D11 当前主用：腾讯云 CVM 自建 Milvus 3.0.x）。

说明：
- 腾讯云 VectorDB 当前未开放，项目改用 PRD/SPEC 预留的 Milvus 回退方案（VECTOR_STORE=milvus）；
- 通过 pymilvus 3.0.4 的 MilvusClient 访问 Milvus（默认 http://<host>:19530，配置项 MILVUS_URL）；
- 集合 schema v2：显式 INT64 主键 chunk_id + dense_vector(1024, COSINE) + sparse_vector(BM25, IP)
  + 全部标量字段（含数组字段 acl_roles / acl_departments / equipment_model，供先过滤后召回）；
- 过滤表达式为 Milvus 语法（status == "active" and (ARRAY_CONTAINS(...) or ...)），由 acl_expr.py 生成；
- 业务代码只通过 VectorStore 适配层访问，不直接 import pymilvus。
"""
from __future__ import annotations  # 延迟类型解析

from typing import Any, Optional  # 类型注解

from config.vector_store_config import vector_store_config  # 向量库配置（MILVUS_URL / 集合名）
from processor.common.constants import STORE_MILVUS  # 实现标识
from processor.common.schemas import Chunk, IndexMeta, RetrievalHit  # 公共数据结构
from processor.common.vector_store.base import (  # 基类、主键算法与行转换
    VectorStore, VectorStoreError, chunk_id_of, hit_from_row,
)

# 检索时需要带回的标量字段（不含向量字段，避免无谓流量）
OUTPUT_FIELDS: list[str] = [  # 与 Chunk / RetrievalHit 字段一一对应
    "chunk_id",  # 主键
    "content",  # 正文
    "doc_id",  # 文档 ID
    "file_title",  # 文档标题
    "doc_version",  # 版本号
    "status",  # staging / active
    "effective_date",  # 生效日期
    "page",  # 起始页
    "page_end",  # 结束页
    "section_title",  # 章节标题
    "parent_title",  # 上级标题
    "part",  # 章节内序号
    "equipment_model",  # 型号数组
    "department",  # 责任部门
    "acl_roles",  # 角色 ACL 数组
    "acl_departments",  # 部门 ACL 数组
    "chunk_strategy",  # 切块策略
    "source_path",  # 原 PDF 路径
]

MAX_QUERY_LIMIT = 16384  # Milvus 单次 query 返回条数上限（用于裁掉过大的 limit）


def _esc(value: str) -> str:  # 过滤表达式字符串转义（避免引号破坏语法）
    return str(value).replace("\\", "\\\\").replace('"', '\\"')  # 转义反斜杠与双引号


class MilvusStore(VectorStore):  # Milvus 实现（当前主用，VECTOR_STORE=milvus）
    kind = STORE_MILVUS  # 标识：milvus（acl_expr 按 Milvus 语法生成 ARRAY_CONTAINS 表达式）

    def __init__(self, collection: Optional[str] = None) -> None:  # 构造：记录配置，连接与客户端懒加载
        cfg = vector_store_config  # 取全局配置
        self.collection = collection or cfg.collection  # 集合名（默认 kb_chunks_v2）
        self._cfg = cfg  # 保存配置供后续使用
        self._client: Any = None  # pymilvus MilvusClient（懒加载）
        self._loaded = False  # 是否已执行过 load_collection（本进程内缓存）

    # ---------- 连接与集合 ----------
    def _connect(self) -> None:  # 延迟创建 MilvusClient
        if self._client is not None:  # 已创建则复用
            return  # 无需重复创建
        try:  # 延迟导入，避免未安装 pymilvus 时影响其他模块导入
            from pymilvus import MilvusClient  # pymilvus 3.0 客户端
        except Exception as exc:  # 未安装或版本不兼容
            raise VectorStoreError("RETRIEVAL_UNAVAILABLE", f"pymilvus 未安装或不可用：{exc}") from exc  # 转统一错误
        if not self._cfg.milvus_url:  # 缺少连接地址
            raise VectorStoreError("RETRIEVAL_UNAVAILABLE", "缺少 MILVUS_URL 配置")  # 明确报错
        try:  # 构造客户端（MilvusClient 在首次 RPC 时才真正连网）
            self._client = MilvusClient(uri=self._cfg.milvus_url, timeout=10)  # 使用配置里的 Milvus 地址
        except Exception as exc:  # 构造失败（地址格式错误等）
            raise VectorStoreError("RETRIEVAL_UNAVAILABLE", f"Milvus 客户端创建失败：{exc}") from exc  # 转统一错误

    def _ensure_loaded(self) -> None:  # 确保集合已 load 到内存（search/query 前置条件）
        if self._loaded:  # 本进程已加载过
            return  # 直接返回
        try:  # 幂等加载（已加载时 Milvus 会直接返回成功）
            self._client.load_collection(self.collection)  # 加载集合
        except Exception:  # 集合不存在等异常留给后续操作给出明确错误
            pass  # 忽略加载异常
        self._loaded = True  # 标记已尝试加载（失败时后续搜索会报出真实错误）

    def _build_schema(self, meta: IndexMeta) -> Any:  # 构造集合 schema（字段与 SPEC §11.4 schema v2 一致）
        from pymilvus import CollectionSchema, DataType, FieldSchema  # 延迟导入 schema 模型
        fields = [  # 字段列表（顺序与写入行一致）
            FieldSchema(name="chunk_id", dtype=DataType.INT64, is_primary=True, auto_id=False),  # 显式主键（确定性 INT64）
            FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=int(meta.embedding_dim)),  # 稠密向量 1024 维
            FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),  # 稀疏向量（BM25 tokenId→权重）
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),  # 片段正文
            FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=64),  # 文档 ID
            FieldSchema(name="file_title", dtype=DataType.VARCHAR, max_length=256),  # 文档标题
            FieldSchema(name="doc_version", dtype=DataType.VARCHAR, max_length=32),  # 版本号
            FieldSchema(name="status", dtype=DataType.VARCHAR, max_length=16),  # staging / active
            FieldSchema(name="effective_date", dtype=DataType.VARCHAR, max_length=32),  # 生效日期
            FieldSchema(name="page", dtype=DataType.INT64),  # 起始页
            FieldSchema(name="page_end", dtype=DataType.INT64),  # 结束页
            FieldSchema(name="section_title", dtype=DataType.VARCHAR, max_length=1024),  # 章节标题
            FieldSchema(name="parent_title", dtype=DataType.VARCHAR, max_length=1024),  # 上级标题
            FieldSchema(name="part", dtype=DataType.INT64),  # 章节内序号
            FieldSchema(name="equipment_model", dtype=DataType.ARRAY, element_type=DataType.VARCHAR, max_capacity=16, max_length=128),  # 型号数组
            FieldSchema(name="department", dtype=DataType.VARCHAR, max_length=128),  # 责任部门
            FieldSchema(name="acl_roles", dtype=DataType.ARRAY, element_type=DataType.VARCHAR, max_capacity=16, max_length=64),  # 角色 ACL 数组
            FieldSchema(name="acl_departments", dtype=DataType.ARRAY, element_type=DataType.VARCHAR, max_capacity=16, max_length=64),  # 部门 ACL 数组
            FieldSchema(name="chunk_strategy", dtype=DataType.VARCHAR, max_length=32),  # 切块策略
            FieldSchema(name="source_path", dtype=DataType.VARCHAR, max_length=512),  # 原 PDF 路径
        ]
        return CollectionSchema(  # 组装集合 schema
            fields=fields,  # 字段定义
            description="封测企业内部知识库切片（schema v2，Milvus）",  # 集合说明
            enable_dynamic_field=False,  # 关闭动态字段（字段契约固定）
        )

    def ensure_collection(self, meta: IndexMeta) -> None:  # 确保集合存在（不存在则建 schema + 索引）
        self._connect()  # 先创建客户端
        try:  # 检查集合是否已存在
            exists = bool(self._client.has_collection(self.collection))  # 是否存在
        except Exception as exc:  # 连接失败
            raise VectorStoreError("RETRIEVAL_UNAVAILABLE", f"Milvus 连接失败：{exc}") from exc  # 转统一错误
        if exists:  # 已存在：直接确保加载
            self._ensure_loaded()  # 加载集合
            return  # 无需重建
        try:  # 不存在：建 schema 与向量索引
            schema = self._build_schema(meta)  # 字段定义
            index_params = self._client.prepare_index_params()  # 索引参数容器
            index_params.add_index(  # 稠密向量索引
                field_name="dense_vector",  # 字段名
                index_type="HNSW",  # HNSW 图索引
                metric_type="COSINE",  # 余弦相似度
                params={"M": 16, "efConstruction": 200},  # 图参数（小规模足够）
            )
            index_params.add_index(  # 稀疏向量索引
                field_name="sparse_vector",  # 字段名
                index_type="SPARSE_INVERTED_INDEX",  # 稀疏倒排索引
                metric_type="IP",  # 内积（BM25 权重相乘求和）
                params={"inverted_index_algo": "DAAT_MAXSCORE"},  # 默认倒排检索算法
            )
            self._client.create_collection(  # 创建集合并建索引
                collection_name=self.collection,  # 集合名
                schema=schema,  # 字段定义
                index_params=index_params,  # 索引定义
            )
            self._loaded = False  # 新建后需要重新加载
            self._ensure_loaded()  # 加载集合
        except Exception as exc:  # 建集合失败
            raise VectorStoreError("RETRIEVAL_UNAVAILABLE", f"Milvus 建集合失败：{exc}") from exc  # 转统一错误

    def ping(self) -> bool:  # 连通性检查（doctor 用）
        try:  # 任何异常都视为 down
            self._connect()  # 创建客户端
            self._client.list_collections()  # 发起一次轻量 RPC
            return True  # 成功即 up
        except Exception:  # 连接/鉴权/网络失败
            return False  # 返回 down

    # ---------- 写入与版本切换 ----------
    @staticmethod  # 纯函数：单个 chunk 转成写入行
    def _chunk_to_row(chunk: Chunk, dense: list[float], sparse: dict[int, float]) -> dict[str, Any]:  # 组装一条 Milvus 行
        return {  # 字段名必须与 schema 一致
            "chunk_id": chunk_id_of(chunk),  # 确定性主键（同 doc_id+version+index 重复导入幂等）
            "dense_vector": [float(x) for x in dense],  # 稠密向量（float 列表）
            "sparse_vector": {int(k): float(v) for k, v in (sparse or {}).items() if int(k) >= 0 and float(v) > 0},  # 稀疏向量（过滤非正权重，Milvus 不接受负值）
            "content": chunk.content,  # 正文
            "doc_id": chunk.doc_id,  # 文档 ID
            "file_title": chunk.file_title,  # 文档标题
            "doc_version": chunk.doc_version,  # 版本号
            "status": chunk.status,  # staging / active
            "effective_date": chunk.effective_date,  # 生效日期
            "page": int(chunk.page),  # 起始页
            "page_end": int(chunk.page_end),  # 结束页
            "section_title": chunk.section_title,  # 章节标题
            "parent_title": chunk.parent_title,  # 上级标题
            "part": int(chunk.part),  # 章节内序号
            "equipment_model": list(chunk.equipment_model),  # 型号数组
            "department": chunk.department,  # 责任部门
            "acl_roles": list(chunk.acl_roles),  # 角色 ACL 数组
            "acl_departments": list(chunk.acl_departments),  # 部门 ACL 数组
            "chunk_strategy": chunk.chunk_strategy,  # 切块策略
            "source_path": chunk.source_path,  # 原 PDF 路径
        }

    def upsert_rows(self, chunks: list[Chunk], dense: list[list[float]], sparse: list[dict[int, float]]) -> int:  # 按 chunk_id 幂等 upsert
        self._connect()  # 确保客户端存在
        if not chunks:  # 空写入
            return 0  # 直接返回 0
        rows = [self._chunk_to_row(c, d, s) for c, d, s in zip(chunks, dense, sparse)]  # 组装全部行
        try:  # 调用 Milvus upsert
            res = self._client.upsert(collection_name=self.collection, data=rows)  # 按主键覆盖写入
        except Exception as exc:  # 写入失败
            raise VectorStoreError("INGEST_FAILED", f"Milvus 写入失败：{exc}") from exc  # 转统一错误
        count = int((res or {}).get("upsert_count", len(rows)) or 0) if isinstance(res, dict) else len(rows)  # 取写入条数（缺失时按请求条数）
        return count or len(rows)  # 返回实际写入条数

    def delete_doc(self, doc_id: str, keep_version: Optional[str] = None) -> int:  # 删除某文档的 chunk（可保留指定版本）
        self._connect()  # 确保客户端存在
        expr = self.eq_expr("doc_id", doc_id)  # 基础过滤：doc_id == "SYN-xxx"
        if keep_version is not None:  # 需要保留当前版本时
            expr = f'{expr} and doc_version != "{_esc(keep_version)}"'  # 追加版本不等条件
        try:  # 调用按表达式删除
            res = self._client.delete(collection_name=self.collection, filter=expr)  # 删除匹配行
        except Exception as exc:  # 删除失败
            raise VectorStoreError("INGEST_FAILED", f"Milvus 删除失败：{exc}") from exc  # 转统一错误
        if isinstance(res, dict):  # 新版服务端返回 {"delete_count": N}
            return int(res.get("delete_count", res.get("deleted_count", 0)) or 0)  # 取删除条数
        if isinstance(res, list):  # 旧版服务端返回已删除主键列表
            return len(res)  # 条数即长度
        return 0  # 其他结构按 0 处理

    @staticmethod
    def _normalize_sparse_vector(value: Any) -> dict[int, float]:  # 把 Milvus 查询返回的稀疏向量规范成 {int: float}
        if isinstance(value, dict):  # {tokenId: weight} 形式
            return {int(k): float(v) for k, v in value.items() if int(k) >= 0 and float(v) > 0}  # 过滤非正权重
        out: dict[int, float] = {}  # 其他形式的结果字典
        if isinstance(value, (list, tuple)):  # [(index, value)] 或 [{"index":..,"value":..}]
            for item in value:  # 逐项转换
                if isinstance(item, dict):  # 字典项
                    idx = item.get("index", item.get("id"))  # 取索引
                    val = item.get("value", item.get("weight"))  # 取权重
                    if idx is not None and val is not None:  # 两者齐全
                        out[int(idx)] = float(val)  # 记录
                elif isinstance(item, (list, tuple)) and len(item) >= 2:  # 二元组项
                    out[int(item[0])] = float(item[1])  # 记录
        return {k: v for k, v in out.items() if k >= 0 and v > 0}  # 过滤非正权重

    def delete_rows(self, filter_expr: str) -> int:  # 按过滤表达式删除记录（幂等：重复执行删除 0 条不报错）
        self._connect()  # 确保客户端存在
        self._ensure_loaded()  # 确保集合已加载
        if not filter_expr or not str(filter_expr).strip():  # 禁止空过滤（避免误删全库）
            raise VectorStoreError("INGEST_FAILED", "delete_rows 过滤表达式不能为空")  # 明确报错
        try:  # 调用 Milvus 条件删除
            res = self._client.delete(collection_name=self.collection, filter=filter_expr)  # 删除匹配行
        except Exception as exc:  # 删除失败
            raise VectorStoreError("INGEST_FAILED", f"Milvus 条件删除失败：{exc}") from exc  # 转统一错误
        if isinstance(res, dict):  # 新版服务端返回 {"delete_count": N}
            return int(res.get("delete_count", res.get("deleted_count", 0)) or 0)  # 取删除条数
        if isinstance(res, list):  # 旧版服务端返回主键列表
            return len(res)  # 条数即长度
        return 0  # 其他结构按 0

    def archive_doc(self, doc_id: str, keep_version: Optional[str] = None) -> int:  # 把同 doc_id 旧版本 active chunk 置为 archived（不删除）
        self._connect()  # 确保客户端存在
        self._ensure_loaded()  # 确保集合已加载
        expr = f'{self.eq_expr("doc_id", doc_id)} and status == "active"'  # 旧版 active 行
        if keep_version is not None:  # 保留新版本（不被归档）
            expr = f'{expr} and doc_version != "{_esc(keep_version)}"'  # 排除当前正在发布的新版本
        fields = OUTPUT_FIELDS + ["dense_vector", "sparse_vector"]  # 查询字段：标量 + 向量（upsert 需完整行）
        try:  # 查询旧版 active 行（含向量）
            rows = self._client.query(collection_name=self.collection, filter=expr, output_fields=fields, limit=MAX_QUERY_LIMIT)  # 拉取旧版行
        except Exception as exc:  # 查询失败
            raise VectorStoreError("INGEST_FAILED", f"Milvus 查询旧版本失败：{exc}") from exc  # 转统一错误
        if not rows:  # 没有旧版 active
            return 0  # 返回 0
        update_rows: list[dict[str, Any]] = []  # 待 upsert 的归档行
        for row in rows:  # 逐行转换
            data = dict(row)  # 复制原始行
            if "chunk_id" not in data and "id" in data:  # 兼容主键字段名
                data["chunk_id"] = data["id"]  # 统一为 chunk_id
            dense = data.get("dense_vector")  # 取稠密向量
            if dense is None:  # Milvus 未返回向量字段时无法原地更新
                raise VectorStoreError("INGEST_FAILED", "归档旧版本失败：Milvus query 未返回 dense_vector（需实测确认 query 可返回向量字段）")  # 明确报错
            data["dense_vector"] = [float(x) for x in dense]  # 规范稠密向量
            data["sparse_vector"] = self._normalize_sparse_vector(data.get("sparse_vector"))  # 规范稀疏向量
            data["status"] = "archived"  # 状态改为作废归档
            update_rows.append(data)  # 收集
        try:  # 批量 upsert 为 archived（主键不变）
            self._client.upsert(collection_name=self.collection, data=update_rows)  # 覆盖原行（仅 status 变化）
        except Exception as exc:  # 写入失败
            raise VectorStoreError("INGEST_FAILED", f"Milvus 归档旧版本失败：{exc}") from exc  # 转统一错误
        return len(update_rows)  # 返回归档条数

    # ---------- 检索 ----------
    @staticmethod  # 纯函数：把 MilvusClient 返回的嵌套结果转成 RetrievalHit 列表
    def _rows_to_hits(res: Any, *, score_key: str = "hybrid_score") -> list[RetrievalHit]:  # 结果结构：List[List[dict]]
        hits: list[RetrievalHit] = []  # 收集结果
        if not isinstance(res, list):  # 非预期结构
            return hits  # 返回空
        for group in res:  # 外层：每个查询一组结果（单查询只有一组）
            items = group if isinstance(group, list) else [group]  # 兼容单条结构
            for item in items:  # 逐条命中
                if not isinstance(item, dict):  # 跳过非字典项
                    continue  # 继续
                data = dict(item.get("entity") or {})  # 取出标量字段字典
                if "chunk_id" not in data and "id" in item:  # SDK 用 id 表示主键时
                    data["chunk_id"] = item["id"]  # 统一成 chunk_id
                data[score_key] = item.get("distance")  # 记录本路得分（混合检索为融合分）
                hits.append(hit_from_row(data))  # 转成统一 RetrievalHit
        return hits  # 返回结果列表

    def hybrid_search(self, dense: list[float], sparse: dict[int, float], filter_expr: str, *, top_k_dense: int, top_k_sparse: int, limit: int, weights: tuple[float, float]) -> list[RetrievalHit]:  # 稠密+稀疏混合检索（过滤前置）
        self._connect()  # 确保客户端存在
        if not sparse:  # 没有稀疏向量（如关闭稀疏或空编码）
            return self.dense_search(dense, filter_expr, limit=limit)  # 退化为纯稠密检索
        self._ensure_loaded()  # 确保集合已加载
        try:  # 延迟导入混合检索请求与融合器
            from pymilvus import AnnSearchRequest, WeightedRanker  # pymilvus 混合检索模型
        except Exception as exc:  # 导入失败
            raise VectorStoreError("RETRIEVAL_UNAVAILABLE", f"pymilvus 混合检索模型导入失败：{exc}") from exc  # 转统一错误
        sparse_data = {int(k): float(v) for k, v in sparse.items() if int(k) >= 0 and float(v) > 0}  # 稀疏查询向量（过滤非正权重）
        try:  # 构造两路检索请求（同一过滤表达式，先过滤后召回）
            reqs = [  # 稠密路 + 稀疏路
                AnnSearchRequest(  # 稠密向量检索请求
                    data=[[float(x) for x in dense]],  # 查询稠密向量（外层列表表示单条查询）
                    anns_field="dense_vector",  # 稠密向量字段
                    param={"metric_type": "COSINE", "params": {"ef": 64}},  # 余弦相似度与 HNSW 搜索参数
                    limit=int(top_k_dense),  # 稠密路召回条数
                    expr=filter_expr,  # 标量过滤（status/ACL/型号）
                ),
                AnnSearchRequest(  # 稀疏向量检索请求
                    data=[sparse_data],  # 查询稀疏向量（dict tokenId→权重）
                    anns_field="sparse_vector",  # 稀疏向量字段
                    param={"metric_type": "IP"},  # 内积
                    limit=int(top_k_sparse),  # 稀疏路召回条数
                    expr=filter_expr,  # 与稠密路相同的标量过滤
                ),
            ]
            ranker = WeightedRanker(float(weights[0]), float(weights[1]), norm_score=True)  # 加权融合 0.8/0.2（分数量纲归一化）
            res = self._client.hybrid_search(  # 执行混合检索
                collection_name=self.collection,  # 集合名
                reqs=reqs,  # 两路请求
                ranker=ranker,  # 路内融合策略
                limit=int(limit),  # 返回条数
                output_fields=OUTPUT_FIELDS,  # 返回标量字段
            )
        except Exception as exc:  # 检索失败
            raise VectorStoreError("RETRIEVAL_UNAVAILABLE", f"Milvus 混合检索失败：{exc}") from exc  # 转统一错误
        return self._rows_to_hits(res, score_key="hybrid_score")  # 转换为统一结果

    def dense_search(self, dense: list[float], filter_expr: str, *, limit: int) -> list[RetrievalHit]:  # 仅稠密检索（关闭稀疏时）
        self._connect()  # 确保客户端存在
        self._ensure_loaded()  # 确保集合已加载
        try:  # 调用 Milvus 向量检索
            res = self._client.search(  # 单路稠密检索
                collection_name=self.collection,  # 集合名
                data=[[float(x) for x in dense]],  # 查询向量
                anns_field="dense_vector",  # 稠密向量字段
                search_params={"metric_type": "COSINE", "params": {"ef": 64}},  # 余弦相似度与 HNSW 搜索参数
                filter=filter_expr or "",  # 标量过滤（先过滤后召回）
                limit=int(limit),  # 返回条数
                output_fields=OUTPUT_FIELDS,  # 返回标量字段
            )
        except Exception as exc:  # 检索失败
            raise VectorStoreError("RETRIEVAL_UNAVAILABLE", f"Milvus 稠密检索失败：{exc}") from exc  # 转统一错误
        return self._rows_to_hits(res, score_key="dense_score")  # 记录稠密分

    # ---------- 检视（inspect-index 用） ----------
    def query_rows(self, filter_expr: str, output_fields: list[str], limit: int = 1000) -> list[dict[str, Any]]:  # 按标量条件查询记录
        self._connect()  # 确保客户端存在
        self._ensure_loaded()  # 确保集合已加载
        expr = filter_expr or "chunk_id >= 0"  # 空过滤时用恒真表达式（chunk_id 非负）
        try:  # 调用标量查询
            rows = self._client.query(  # 按表达式取行
                collection_name=self.collection,  # 集合名
                filter=expr,  # 过滤表达式
                output_fields=list(output_fields),  # 需要的字段
                limit=min(int(limit), MAX_QUERY_LIMIT),  # 受 Milvus 单次上限约束
            )
        except Exception as exc:  # 查询失败
            raise VectorStoreError("RETRIEVAL_UNAVAILABLE", f"Milvus 标量查询失败：{exc}") from exc  # 转统一错误
        out: list[dict[str, Any]] = []  # 结果列表
        for row in rows or []:  # 逐行转换
            data = dict(row)  # 复制为普通字典
            if "id" in data and "chunk_id" not in data:  # 统一主键字段名
                data["chunk_id"] = data["id"]  # 别名
            out.append(data)  # 收集
        return out  # 返回记录

    def count(self, filter_expr: str) -> int:  # 按标量条件统计条数
        self._connect()  # 确保客户端存在
        self._ensure_loaded()  # 确保集合已加载
        expr = filter_expr or "chunk_id >= 0"  # 空过滤用恒真表达式
        try:  # 优先用 count(*) 聚合计数
            rows = self._client.query(collection_name=self.collection, filter=expr, output_fields=["count(*)"])  # 聚合查询
            if rows and isinstance(rows[0], dict):  # 返回 [{ "count(*)": N }]
                for key in ("count(*)", "count"):  # 兼容不同字段名
                    if key in rows[0]:  # 命中
                        return int(rows[0][key])  # 返回计数
        except Exception:  # 聚合不被支持时回退
            pass  # 走下面的拉主键计数
        return len(self.query_rows(expr, ["chunk_id"], limit=MAX_QUERY_LIMIT))  # 回退：拉主键计数

    def eq_expr(self, field: str, value: str) -> str:  # Milvus 风格过滤表达式：field == "value"
        return f'{field} == "{_esc(value)}"'  # 字符串转义后拼接


__all__ = ["MilvusStore", "OUTPUT_FIELDS"]  # 对外导出
