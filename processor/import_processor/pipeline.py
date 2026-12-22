"""离线入库流水线（import_processor/pipeline.py，F1 / F2）。

流程：manifest 校验 → 本地 PyMuPDF 解析（缓存）→ 切块 → 腾讯云 Embedding + BM25 → staging 写入 → 切换 active → 报告。
单文档失败只记录错误码并继续处理其他文档（E15/E16/E18）。
"""
from __future__ import annotations  # 延迟类型解析

import json  # 报告序列化
from datetime import datetime, timezone  # 时间戳
from pathlib import Path  # 路径处理
from typing import Any, Optional  # 类型注解

from config.app_config import app_config  # 全局配置
from processor.common.error_codes import (  # 错误码
    EMBEDDING_UNAVAILABLE, INDEX_META_MISMATCH, INGEST_FAILED, KBError,
)
from processor.common.schemas import DocMeta  # 文档登记
from processor.import_processor import index_writer  # 索引写入与切换
from processor.import_processor.chunkers.base import chunk_document  # 切块入口
from processor.import_processor.embedding import embed_chunks  # 向量化编排
from processor.import_processor.parsers.pymupdf_parser import parse_document  # 本地解析器
from processor.import_processor.validators.manifest_validator import current_docs  # manifest 读取（现行版）
from utils.pii_scan import scan_path  # PII 正则扫描


def ingest_document(  # 入库单份文档（现行版），返回该文档的报告条目（不抛异常）
    meta: DocMeta,  # 文档登记（现行版本）
    *,
    parse_only: bool = False,  # 仅解析（不切块/不入库）
    chunk_only: bool = False,  # 仅解析+切块（不入库）
    force_reparse: bool = False,  # 忽略解析缓存
    dry_run: bool = False,  # 干跑：完成解析/切块/向量化但不写索引、不切换
) -> dict[str, Any]:  # 返回报告条目
    entry: dict[str, Any] = {  # 报告条目（先放基础标识）
        "doc_id": meta.doc_id, "version": meta.version, "title": meta.title,  # 文档标识
        "status": "ok",  # 初始状态：成功（失败时改写）
    }
    try:  # 统一捕获业务错误/未知错误
        if dry_run:  # 干跑模式不加文件锁（避免占用）
            return _run_ingest(meta, entry, parse_only, chunk_only, force_reparse, dry_run)  # 直接执行
        with index_writer.doc_lock(meta.doc_id):  # 同一 doc_id 串行导入（INGEST_LOCKED）
            return _run_ingest(meta, entry, parse_only, chunk_only, force_reparse, dry_run)  # 持锁执行
    except KBError as exc:  # 业务错误：记入失败清单
        entry.update({"status": "failed", "error_code": exc.code, "error": exc.message})  # 记录错误码与消息
        return entry  # 返回失败条目
    except Exception as exc:  # 未预期错误
        entry.update({"status": "failed", "error_code": INGEST_FAILED, "error": f"未预期错误：{exc}"})  # 兜底错误码
        return entry  # 返回失败条目


def _run_ingest(  # 入库单文档的实际步骤
    meta: DocMeta, entry: dict[str, Any], parse_only: bool, chunk_only: bool, force_reparse: bool, dry_run: bool,
) -> dict[str, Any]:  # 返回更新后的报告条目
    # ===== 1) 本地 PyMuPDF 解析（文本型 PDF，无 OCR）=====
    parsed = parse_document(meta, force=force_reparse)  # 解析（缓存命中直接返回）
    entry["pages"] = parsed.pages  # 记录页数
    entry["blocks"] = len(parsed.blocks)  # 记录块数
    if parse_only:  # 仅解析模式到此结束
        return entry  # 返回条目
    # ===== 2) 切块（结构感知 / 递归）=====
    chunks = chunk_document(parsed, meta)  # 按默认策略切块（app_config.chunk_strategy）
    entry["chunks"] = len(chunks)  # 记录切片数
    entry["strategy"] = chunks[0].chunk_strategy if chunks else app_config.chunk_strategy  # 记录策略
    entry["avg_chars"] = round(sum(c.char_count for c in chunks) / max(1, len(chunks)), 1)  # 平均长度
    if chunk_only:  # 仅切块模式到此结束
        return entry  # 返回条目
    # ===== 3) 向量化（腾讯云 Embedding API + tcvdb-text BM25）=====
    dense, sparse = embed_chunks(chunks)  # 稠密 + 稀疏向量
    if dry_run:  # 干跑：向量化成功后直接返回，不写索引
        entry["dry_run"] = True  # 标记干跑
        return entry  # 返回条目
    # ===== 4) 校验 index_meta + 确保集合 + staging 写入 =====
    store, _meta = index_writer.ensure_collection()  # 校验 index_meta 并确保集合存在
    staged = index_writer.insert_staging(store, chunks, dense, sparse)  # 写入 staging（不可检索）
    # ===== 5) 切换 active（删同 doc_id 旧版本 → 当前版本置 active）=====
    result = index_writer.activate_version(store, meta.doc_id, meta.version, staged, dense, sparse)  # 两阶段切换
    entry["archived_old"] = result.get("archived_old", 0)  # 记录归档的旧版本条数（旧 active → archived）
    entry["deleted_old"] = result.get("deleted_old", 0)  # 兼容旧字段（等于归档条数）
    entry["stale_removed"] = result.get("stale_removed", 0)  # 清理的同版本旧残留条数
    entry["activated"] = result["activated"]  # 记录激活条数
    return entry  # 返回条目


def ingest_batch(  # 批量入库入口（CLI / 测试使用）
    *,
    manifest_path: Optional[str] = None,  # manifest 路径
    doc_ids: Optional[list[str]] = None,  # 只处理指定 doc_id（None 表示全部）
    parse_only: bool = False,  # 仅解析
    chunk_only: bool = False,  # 仅切块
    force_reparse: bool = False,  # 忽略解析缓存
    dry_run: bool = False,  # 干跑
    report_path: Optional[str] = None,  # 报告输出路径（None 用默认目录+时间戳）
) -> dict[str, Any]:  # 返回整批报告
    docs = current_docs(manifest_path)  # 只处理 manifest 中“现行”的条目
    if doc_ids:  # 指定了 doc_id 白名单
        wanted = set(doc_ids)  # 转成集合
        docs = [d for d in docs if d.doc_id in wanted]  # 过滤
    results: list[dict[str, Any]] = []  # 各文档结果
    for meta in docs:  # 逐份处理（单份失败不影响其他）
        results.append(ingest_document(  # 入库单份并收集报告条目
            meta, parse_only=parse_only, chunk_only=chunk_only,  # 模式参数
            force_reparse=force_reparse, dry_run=dry_run,  # 缓存与干跑参数
        ))
    # ===== PII 扫描（入库前语料检查：手机号/身份证/银行卡号命中数应为 0）=====
    raw_dir = Path(app_config.raw_dir)  # 原始语料目录
    pii_hits, pii_files = scan_path(raw_dir) if raw_dir.exists() else ([], 0)  # 扫描（目录不存在则空结果）
    succeeded = [r for r in results if r.get("status") == "ok"]  # 成功清单
    failed = [r for r in results if r.get("status") != "ok"]  # 失败清单
    report: dict[str, Any] = {  # 组装整批报告
        "run_at": datetime.now(timezone.utc).isoformat(),  # 运行时间
        "manifest": str(manifest_path or app_config.manifest_path),  # manifest 路径
        "summary": {"total": len(results), "succeeded": len(succeeded), "failed": len(failed)},  # 汇总计数
        "succeeded": succeeded,  # 成功明细
        "failed": failed,  # 失败明细（含 error_code）
        "pii_scan": {"files": pii_files, "hits": len(pii_hits), "details": pii_hits[:50]},  # PII 扫描结果
    }
    out = Path(report_path) if report_path else Path(app_config.report_dir) / f"ingest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"  # 报告路径
    out.parent.mkdir(parents=True, exist_ok=True)  # 确保目录存在
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")  # 落盘报告
    report["report_path"] = str(out)  # 回写报告路径
    return report  # 返回报告


__all__ = ["ingest_document", "ingest_batch"]  # 对外导出
