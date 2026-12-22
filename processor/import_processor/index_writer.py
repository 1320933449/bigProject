"""索引写入与版本切换（index_writer.py，F2 / F3 / D4 / D11 / E18）。

职责：
- index_meta.json 的生成/校验（INDEX_META_MISMATCH）；
- staging 写入 → 切换 active（删旧同 doc_id 版本）两阶段切换；
- 同一 doc_id 导入文件锁（INGEST_LOCKED）；
- inspect-index 统计（供 CLI 使用）。
所有向量库访问都经 VectorStore 适配层（默认 TencentVectorDBStore）。
"""
from __future__ import annotations  # 延迟类型解析

import json  # 读写 index_meta.json
import os  # 文件锁
from contextlib import contextmanager  # 上下文管理器（with 语法）
from dataclasses import replace  # 复制并修改 dataclass
from datetime import datetime, timezone  # 时间戳
from pathlib import Path  # 路径处理
from typing import Any, Iterator, Optional  # 类型注解

from config.app_config import app_config  # 全局配置
from config.embedding_config import embedding_config  # Embedding 配置（模型/维度/BM25 标识）
from config.vector_store_config import vector_store_config  # 向量库配置
from processor.common.constants import CHUNK_STATUS_ACTIVE, CHUNK_STATUS_STAGING  # chunk 状态
from processor.common.error_codes import (  # 错误码
    INDEX_META_MISMATCH, INGEST_FAILED, INGEST_LOCKED, KBError,
)
from processor.common.schemas import Chunk, IndexMeta  # 数据结构
from processor.common.vector_store import VectorStore, get_vector_store  # 适配层


# ==================== index_meta.json ====================
def expected_index_meta() -> IndexMeta:  # 按当前配置生成“应有的”索引元数据
    return IndexMeta(  # 逐字段来自配置
        schema_version="v2",  # 集合 schema 版本
        vector_store=vector_store_config.store,  # 向量库实现标识
        collection=vector_store_config.collection,  # 集合名
        embedding_model=embedding_config.model,  # Embedding 模型名
        embedding_dim=embedding_config.dim,  # 向量维度
        bm25_encoder=embedding_config.bm25_encoder_name,  # BM25 编码器标识
        max_chunk_chars=app_config.chunk_max_chars,  # 切块上限
        built_at=datetime.now(timezone.utc).isoformat(),  # 生成/写入时间
    )


def _meta_path() -> Path:  # index_meta.json 路径
    return Path(vector_store_config.index_meta_path)  # 默认 data/index_meta.json


def read_index_meta() -> Optional[dict[str, Any]]:  # 读取已有索引元数据（不存在返回 None）
    p = _meta_path()  # 路径
    if not p.exists():  # 文件不存在
        return None  # 返回 None
    return json.loads(p.read_text(encoding="utf-8"))  # 解析 JSON


def validate_or_init_index_meta(meta: Optional[IndexMeta] = None) -> IndexMeta:  # 校验已有元数据；不存在则写入
    want = meta or expected_index_meta()  # 期望值
    p = _meta_path()  # 路径
    existing = read_index_meta()  # 已有内容
    if existing is None:  # 首次运行：写入元数据
        p.parent.mkdir(parents=True, exist_ok=True)  # 确保目录存在
        p.write_text(json.dumps(want.__dict__, ensure_ascii=False, indent=2), encoding="utf-8")  # 落盘
        return want  # 返回期望元数据
    keys = ("schema_version", "vector_store", "collection", "embedding_model", "embedding_dim", "bm25_encoder", "max_chunk_chars")  # 必须一致的字段
    diffs = {k: (existing.get(k), getattr(want, k)) for k in keys if existing.get(k) != getattr(want, k)}  # 找出不一致项
    if diffs:  # 存在不一致
        raise KBError(  # 直接报错，提示重建索引
            INDEX_META_MISMATCH,  # 错误码
            f"index_meta.json 与当前配置不一致（{diffs}），请重建索引或恢复配置",  # 中文说明
            detail={"diffs": {k: list(v) for k, v in diffs.items()}},  # 不一致明细
        )
    return want  # 一致则返回期望元数据


def ensure_collection(store: Optional[VectorStore] = None) -> tuple[VectorStore, IndexMeta]:  # 校验元数据并确保集合存在
    meta = validate_or_init_index_meta()  # 校验/初始化元数据
    st = store or get_vector_store()  # 向量库实现
    st.ensure_collection(meta)  # 确保集合已建好
    return st, meta  # 返回实现与元数据


# ==================== 文件锁（同一 doc_id 串行导入） ====================
@contextmanager  # 上下文管理器：进入加锁，退出释放
def doc_lock(doc_id: str) -> Iterator[None]:  # 按 doc_id 加互斥文件锁
    lock_dir = Path(app_config.lock_dir)  # 锁目录
    lock_dir.mkdir(parents=True, exist_ok=True)  # 确保存在
    lock_path = lock_dir / f"{doc_id}.lock"  # 锁文件
    fd: Optional[int] = None  # 文件描述符
    try:  # 原子创建锁文件
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)  # O_EXCL：已存在则失败
    except FileExistsError as exc:  # 已有导入在进行
        raise KBError(INGEST_LOCKED, f"文档 {doc_id} 正在被另一个导入任务处理（文件锁）") from exc  # E18
    try:  # 持锁期间执行业务
        yield  # 交回控制权
    finally:  # 退出时释放
        try:  # 关闭并删除锁文件
            if fd is not None:  # 描述符有效
                os.close(fd)  # 关闭描述符
            lock_path.unlink(missing_ok=True)  # 删除锁文件
        except Exception:  # 清理失败不影响业务
            pass  # 忽略


# ==================== staging → active 两阶段切换 ====================
def insert_staging(store: VectorStore, chunks: list[Chunk], dense: list[list[float]], sparse: list[dict[int, float]]) -> list[Chunk]:  # 以 staging 状态写入新版本切片（不可检索）
    staged = [replace(c, status=CHUNK_STATUS_STAGING) for c in chunks]  # 强制状态为 staging
    try:  # 写入向量库
        inserted = store.upsert_rows(staged, dense, sparse)  # 按 chunk_id 幂等写入（重复导入覆盖同一主键）
    except KBError:  # 已是业务错误透传
        raise  # 直接抛
    except Exception as exc:  # 其他写入异常
        raise KBError(INGEST_FAILED, f"staging 写入失败：{exc}") from exc  # 包装为 E18
    if inserted != len(staged):  # 写入条数校验（SPEC 步骤③）
        raise KBError(INGEST_FAILED, f"staging 写入条数不符：期望 {len(staged)}，实际 {inserted}")  # E18
    return staged  # 返回 staging 状态的切片（供后续激活使用）


def activate_version(store: VectorStore, doc_id: str, version: str, chunks: list[Chunk], dense: list[list[float]], sparse: list[dict[int, float]]) -> dict[str, int]:  # 切换：旧版归档 archived → 新版 active（不删除旧版，PRD v0.17）
    try:  # 第一步：把同 doc_id 旧版本 active 行置为 archived（归档保留，可受控历史查询）
        archived = store.archive_doc(doc_id, keep_version=version)  # 只归档 doc_version != 当前新版本 的 active 行
    except KBError:  # 已是业务错误透传
        raise  # 直接抛
    except Exception as exc:  # 其他异常
        raise KBError(INGEST_FAILED, f"归档旧版本失败：{exc}") from exc  # 包装 E18
    stale_removed = 0  # 清理的同版本旧 active 残留（同版本重跑时 index 变少的旧片段）
    try:  # 第二步：清理残留（幂等：删除 0 条也成功）
        stale_filter = f'{store.eq_expr("doc_id", doc_id)} and status == "active" and doc_version == "{version}"'  # 同版本旧 active（新 staging 行已覆盖同主键，剩余为旧多余片段）
        stale_removed = store.delete_rows(stale_filter)  # 清掉旧 active 同版本残留
        staging_filter = f'{store.eq_expr("doc_id", doc_id)} and status == "staging" and doc_version != "{version}"'  # 其他版本失败残留 staging
        store.delete_rows(staging_filter)  # 清理其他版本 staging 残留（重复执行删除 0 条）
    except KBError:  # 业务错误透传
        raise  # 直接抛
    except Exception as exc:  # 清理失败
        raise KBError(INGEST_FAILED, f"清理残留切片失败：{exc}") from exc  # 包装 E18
    active_chunks = [replace(c, status=CHUNK_STATUS_ACTIVE) for c in chunks]  # 当前版本置为 active
    try:  # 第三步：用相同主键 upsert 为 active（覆盖 staging 行）
        activated = store.upsert_rows(active_chunks, dense, sparse)  # 按主键覆盖
    except KBError:  # 业务错误透传
        raise  # 直接抛
    except Exception as exc:  # 其他异常
        raise KBError(INGEST_FAILED, f"激活新版本失败：{exc}") from exc  # 包装 E18
    if activated != len(active_chunks):  # 条数校验
        raise KBError(INGEST_FAILED, f"激活条数不符：期望 {len(active_chunks)}，实际 {activated}")  # E18
    return {"archived_old": int(archived), "deleted_old": int(archived), "stale_removed": int(stale_removed), "activated": int(activated)}  # 返回统计（deleted_old 为兼容旧字段）


# ==================== inspect-index ====================
def inspect_index(doc_id: Optional[str] = None, store: Optional[VectorStore] = None) -> dict[str, Any]:  # 统计索引中某文档/全库的各版本与状态
    st = store or get_vector_store()  # 向量库实现
    filter_expr = st.eq_expr("doc_id", doc_id) if doc_id else ""  # 指定文档时按 doc_id 过滤；全库时传空串
    rows = st.query_rows(filter_expr, ["chunk_id", "doc_id", "doc_version", "status"], limit=100000)  # 只取必要标量字段
    versions: dict[tuple[str, str, str], int] = {}  # (doc_id, version, status) → 条数
    for row in rows:  # 聚合统计
        key = (str(row.get("doc_id", "")), str(row.get("doc_version", "")), str(row.get("status", "")))  # 维度键
        versions[key] = versions.get(key, 0) + 1  # 计数 +1
    version_list = [  # 转成易读列表（按文档/版本/状态排序）
        {"doc_id": k[0], "version": k[1], "status": k[2], "chunks": v}  # 单条统计
        for k, v in sorted(versions.items())  # 排序后遍历
    ]
    active_chunks = sum(v for k, v in versions.items() if k[2] == CHUNK_STATUS_ACTIVE)  # 现行版切片总数
    return {  # 返回统计结构
        "doc_id": doc_id,  # 查询的文档（空表示全库）
        "versions": version_list,  # 各版本/状态明细
        "active_chunks": active_chunks,  # 现行版切片数
        "total_chunks": sum(versions.values()),  # 全部切片数（含 staging）
    }


__all__ = [  # 对外导出
    "expected_index_meta", "read_index_meta", "validate_or_init_index_meta", "ensure_collection",
    "doc_lock", "insert_staging", "activate_version", "inspect_index",
]
