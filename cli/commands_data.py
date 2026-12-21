"""数据侧子命令实现（cli/commands_data.py）：doctor / check-manifest / ingest / inspect-index / scan-pii。"""
from __future__ import annotations  # 延迟类型解析

import json  # JSON 输出
import os  # 读取环境变量
from pathlib import Path  # 路径判断


# ==================== doctor ====================
def cmd_doctor(args) -> int:  # 配置与服务连通性检查（脱敏输出，不打印密钥值）
    from config.app_config import app_config  # 全局配置
    from config.embedding_config import embedding_config  # Embedding 配置
    from config.lm_config import lm_config  # LLM 配置
    from config.reranker_config import reranker_config  # RunRerank 配置
    from config.vector_store_config import vector_store_config  # 向量库配置

    checks: list[dict] = []  # 检查项列表：{key, ok, hint}

    def add(key: str, ok: bool, hint: str = "") -> None:  # 追加一条检查
        checks.append({"key": key, "ok": bool(ok), "hint": hint})  # 记录

    add("LLM OPENAI_API_BASE", bool(lm_config.base_url), "腾讯云混元 OpenAI 兼容端点")  # LLM 端点
    add("LLM OPENAI_API_KEY", bool(lm_config.api_key), "混元 API Key")  # LLM Key
    add("LLM LLM_DEFAULT_MODEL", bool(lm_config.llm_model), "模型名")  # LLM 模型
    add("TENCENTCLOUD_SECRET_ID", bool(reranker_config.secret_id), "知识引擎 RunRerank 用")  # 腾讯云 SecretId
    add("TENCENTCLOUD_SECRET_KEY", bool(reranker_config.secret_key), "知识引擎 RunRerank 用")  # 腾讯云 SecretKey
    add("EMBEDDING_API_KEY", bool(embedding_config.api_key), "腾讯云 Embedding API Key（可复用 OPENAI_API_KEY）")  # Embedding Key
    add("EMBEDDING_MODEL/DIM", bool(embedding_config.model) and embedding_config.dim == 1024, "默认 hunyuan-embedding / 1024")  # Embedding 模型/维度
    if vector_store_config.store == "tencent_vectordb":  # 默认：腾讯云 VectorDB
        add("VECTORDB_URL", bool(vector_store_config.vectordb_url), "VectorDB 实例地址")  # 地址
        add("VECTORDB_KEY", bool(vector_store_config.vectordb_key), "VectorDB 访问密钥")  # Key
    else:  # 回退：Milvus
        add("MILVUS_URL", bool(vector_store_config.milvus_url), "回退 Milvus 地址")  # 地址
    add("AUTH_SECRET", bool(os.getenv("AUTH_SECRET")), "JWT 与文件 ticket 签名密钥")  # AUTH_SECRET
    add("MONGO_URL", bool(os.getenv("MONGO_URL")), "MongoDB 连接串")  # Mongo
    add("manifests/docs.yaml", Path(app_config.manifest_path).exists(), "文档清单文件存在")  # manifest 文件
    add("config/users.yaml", Path(app_config.users_path).exists(), "用户表文件存在")  # 用户表文件

    if not getattr(args, "config_only", False):  # 全量模式：追加连通性检查（不打印任何密钥）
        try:  # 向量库连通性
            from processor.common.vector_store import get_vector_store  # 延迟导入
            add("vector_store.ping", get_vector_store().ping(), "向量库连通性")  # ping
        except Exception as exc:  # 构造失败（例如 SDK 未安装）
            add("vector_store.ping", False, f"不可用：{exc}")  # down
        try:  # MongoDB 连通性
            from utils.chat_store import get_chat_store  # 延迟导入
            add("mongo.ping", get_chat_store().ping(), "MongoDB 连通性")  # ping
        except Exception as exc:  # 连接失败
            add("mongo.ping", False, f"不可用：{exc}")  # down

    ok_all = all(c["ok"] for c in checks)  # 是否全部通过
    if getattr(args, "json", False):  # JSON 输出
        print(json.dumps({"ok": ok_all, "checks": checks}, ensure_ascii=False, indent=2))  # 打印 JSON
    else:  # 文本输出
        for c in checks:  # 逐项打印（不包含任何密钥值）
            print(f"[{'OK' if c['ok'] else 'MISSING/DOWN'}] {c['key']}" + (f" —— {c['hint']}" if (not c["ok"] and c["hint"]) else ""))  # 状态行
        print("RESULT:", "OK" if ok_all else "FAILED")  # 总结论
    return 0 if ok_all else 1  # 有问题返回非 0


# ==================== check-manifest ====================
def cmd_check_manifest(args) -> int:  # 校验 manifest（E17）
    from processor.common.constants import DOC_STATUS_CURRENT, ROLE_ALL  # 状态与角色常量
    from processor.common.error_codes import KBError  # 统一错误
    from processor.import_processor.validators.manifest_validator import validate_manifest  # 校验器

    try:  # 执行校验
        metas = validate_manifest(getattr(args, "manifest", None))  # 通过则返回全部条目
    except KBError as exc:  # 校验失败（MANIFEST_INVALID）
        print(f"ERROR {exc.code}: {exc.message}")  # 摘要
        for err in exc.detail.get("errors", []):  # 逐条明细
            print("  -", err)  # 打印问题
        return 1  # 非 0
    doc_ids = sorted({m.doc_id for m in metas})  # 全部 doc_id
    current = [m for m in metas if m.status == DOC_STATUS_CURRENT]  # 现行条目
    restricted = sorted({m.doc_id for m in current if ROLE_ALL not in m.allowed_roles})  # 受限文档（非全员可读）的 doc_id
    print(f"doc_ids={len(doc_ids)}（{','.join(doc_ids)}）, files={len(metas)}, restricted={len(restricted)}")  # 汇总行（SPEC §9.1 期望格式）
    return 0  # 成功


# ==================== ingest ====================
def cmd_ingest(args) -> int:  # 离线入库
    from processor.common.error_codes import KBError  # 统一错误
    from processor.import_processor.pipeline import ingest_batch  # 入库流水线

    try:  # 执行批量入库
        report = ingest_batch(  # 调用流水线
            manifest_path=getattr(args, "manifest", None),  # manifest 路径
            doc_ids=getattr(args, "doc", None),  # 指定 doc_id 白名单
            parse_only=bool(getattr(args, "parse_only", False)),  # 仅解析
            chunk_only=bool(getattr(args, "chunk_only", False)),  # 仅切块
            force_reparse=bool(getattr(args, "force_reparse", False)),  # 强制重解析
            dry_run=bool(getattr(args, "dry_run", False)),  # 干跑
            report_path=getattr(args, "report", None),  # 报告路径
        )
    except KBError as exc:  # manifest 等前置校验失败（整批拒绝）
        print(f"ERROR {exc.code}: {exc.message}")  # 输出错误
        for err in exc.detail.get("errors", []):  # 明细
            print("  -", err)  # 打印
        return 1  # 非 0
    s = report["summary"]  # 汇总
    print(f"total={s['total']} succeeded={s['succeeded']} failed={s['failed']} pii_hits={report['pii_scan']['hits']}")  # 汇总行
    for item in report["succeeded"]:  # 成功明细
        print(f"  [OK] {item['doc_id']} v{item['version']} pages={item.get('pages')} chunks={item.get('chunks')} activated={item.get('activated')}")  # 一行一文档
    for item in report["failed"]:  # 失败明细
        print(f"  [FAIL] {item['doc_id']} v{item['version']} error_code={item.get('error_code')} error={item.get('error')}")  # 含错误码
    print("report:", report.get("report_path"))  # 报告路径
    return 0 if s["failed"] == 0 and report["pii_scan"]["hits"] == 0 else 1  # 有失败或 PII 命中返回非 0


# ==================== inspect-index ====================
def cmd_inspect_index(args) -> int:  # 查看/初始化索引
    from processor.common.error_codes import KBError  # 统一错误
    from processor.import_processor import index_writer  # 索引写入模块

    try:  # 捕获 KBError
        if getattr(args, "init", False):  # --init：校验/初始化 index_meta.json 并确保集合存在
            _store, meta = index_writer.ensure_collection()  # 校验 + 建集合
            if not getattr(args, "json", False):  # 文本模式打印元数据
                print("index_meta:", json.dumps(meta.__dict__, ensure_ascii=False))  # 元数据内容
        stat = index_writer.inspect_index(getattr(args, "doc", None))  # 统计各版本/状态
    except KBError as exc:  # 业务错误
        print(f"ERROR {exc.code}: {exc.message}")  # 输出错误码与消息
        return 1  # 非 0
    print(json.dumps(stat, ensure_ascii=False, indent=2))  # 输出统计（JSON 便于检查）
    active = stat.get("active_chunks", 0)  # 现行版切片数
    staging = sum(v["chunks"] for v in stat.get("versions", []) if v.get("status") == "staging")  # staging 残留数
    if getattr(args, "init", False) and active == 0 and staging == 0:  # 空库是正常状态（首次初始化）
        return 0  # 成功
    return 0  # 查询成功


# ==================== scan-pii ====================
def cmd_scan_pii(args) -> int:  # 语料 PII 扫描
    from utils.pii_scan import scan_path  # 扫描工具

    path = getattr(args, "path", "data/raw") or "data/raw"  # 扫描路径
    if not Path(path).exists():  # 路径不存在
        print(f"路径不存在：{path}")  # 提示
        return 1  # 非 0
    hits, files = scan_path(path)  # 返回命中列表与扫描文件数
    print(f"scanned_files={files} pii_hits={len(hits)}")  # 汇总
    for h in hits[:50]:  # 最多打印 50 条命中
        print(f"  [{h['kind']}] {h.get('file', '')} -> {h['value']}")  # 命中详情
    return 0 if not hits else 1  # 0 命中才成功
