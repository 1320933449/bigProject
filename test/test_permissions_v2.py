"""权限与版本流程 v2 单元测试（PRD v0.17 / SPEC §7.8 T8.1–T8.5）。

覆盖：角色与动作权限、版本号非空校验、版本比较、上传->待审核->审核发布/驳回（上传人≠审核人、同部门）、
历史意图识别与权限兜底、archived 归档切换（fake 存储）、历史版本 PDF 鉴权、归档回答声明。
"""
from __future__ import annotations  # 延迟类型解析

import shutil  # 复制仓库 manifest 到临时目录
from pathlib import Path  # 路径处理

import pytest  # 测试框架
from fastapi import HTTPException  # HTTP 异常（用于 query_service 鉴权测试）

from config.app_config import app_config  # 全局配置（monkeypatch 用）
from processor.common.error_codes import (  # 错误码
    KBError, MANIFEST_INVALID, PENDING_EXISTS, REVIEW_FORBIDDEN, UPLOAD_FORBIDDEN,
    UPLOAD_INVALID, VERSION_CONFLICT, VERSION_TOO_LOW,
)
from processor.common.schemas import Chunk, QueryUnderstanding, UserContext  # 数据结构
from processor.import_processor import upload_manager  # 上传/审核管理
from processor.import_processor import index_writer  # 索引写入（归档切换）
from processor.import_processor.validators.manifest_validator import load_doc_metas, validate_manifest  # manifest 校验
from processor.query_processor.acl_expr import (  # 权限表达式与动作权限
    build_filter_expr, can_review, can_upload, can_view_history,
)
from processor.query_processor.fallback import NOTICE_HISTORY_FORBIDDEN, build_fallback  # 兜底
from processor.query_processor.main_graph import KBQueryWorkflow, NODE_I  # 路由断言
from processor.query_processor.nodes import a_node_query_understand as a_mod  # a 节点模块
from processor.query_processor.nodes import g_node_answer_output as g_mod  # g 节点模块
from processor.query_processor.nodes.a_node_query_understand import NodeQueryUnderstand  # a 节点
from processor.query_processor.nodes.g_node_answer_output import ARCHIVED_DISCLAIMER, NodeAnswerOutput  # g 节点
from processor.query_processor.query_understand import detect_history_intent  # 历史意图关键词


def _user(uid: str) -> UserContext:  # 构造测试用户
    return UserContext(user_id=uid, name=uid, department="设备部", roles=["ENGINEER"])  # 默认设备工程师


@pytest.fixture
def tmp_env(tmp_path, monkeypatch):  # 隔离 manifest / 上传区 / raw 目录
    manifest = tmp_path / "manifests" / "docs.yaml"  # 临时 manifest
    manifest.parent.mkdir(parents=True, exist_ok=True)  # 建目录
    shutil.copy(Path(app_config.manifest_path), manifest)  # 复制仓库 manifest（含 SYN-001 v1.0/v2.0）
    monkeypatch.setattr(app_config, "manifest_path", str(manifest))  # 指向临时 manifest
    monkeypatch.setattr(app_config, "upload_dir", str(tmp_path / "uploads"))  # 临时上传区
    monkeypatch.setattr(app_config, "raw_dir", str(tmp_path / "raw"))  # 临时 raw 目录
    return tmp_path  # 返回临时根目录


# ==================== T8.1 角色与动作权限 ====================

def test_role_permissions_matrix():  # 角色权限矩阵（设备/工艺可查历史，操作工/职能不可）
    eng = UserContext("u_eng", "张工", "设备部", ["ENGINEER"])  # 设备工程师
    proc = UserContext("u_proc", "孙工艺", "工艺部", ["PROCESS"])  # 工艺工程师
    op = UserContext("u_op", "李操作", "生产部", ["OPERATOR"])  # 操作工
    func = UserContext("u_func", "王职能", "人力资源部", ["FUNC"])  # 职能员工
    head = UserContext("u_head_eq", "钱主管", "设备部", ["DEPT_HEAD"])  # 设备部负责人
    hr = UserContext("u_hr", "赵人事", "人力资源部", ["HR"])  # 人事
    mgr = UserContext("u_mgr", "陈经理", "总经办", ["MANAGER"])  # 管理人员
    assert can_view_history(eng) and can_view_history(proc) and can_view_history(head)  # 可查历史
    assert can_view_history(hr) and can_view_history(mgr)  # HR/MANAGER 可查历史
    assert not can_view_history(op) and not can_view_history(func)  # 操作工/职能不可查历史
    assert can_upload(eng) and can_upload(proc) and can_upload(func) and can_upload(hr) and can_upload(head)  # 可上传角色
    assert not can_upload(op) and not can_upload(mgr)  # 操作工/管理人员不可上传
    assert can_review(head, "设备部") and not can_review(head, "工艺部")  # 审核需同部门
    assert not can_review(eng, "设备部")  # 非 DEPT_HEAD 不可审核


def test_acl_expr_archived_and_active():  # 过滤表达式 status 默认为 active，可切换 archived
    eng = _user("u_eng")  # 设备工程师
    active_expr = build_filter_expr(eng, [], "milvus")  # 默认 active
    archived_expr = build_filter_expr(eng, [], "milvus", status="archived")  # 历史查询 archived
    assert 'status == "active"' in active_expr and 'status == "archived"' in archived_expr  # 状态正确
    assert 'ARRAY_CONTAINS(acl_roles, "ENGINEER")' in archived_expr  # ACL 仍然生效


def test_new_reviewer_accounts_exist():  # 新增合成账号可认证
    from utils.auth_utils import get_user_context, authenticate  # 鉴权工具
    assert "PROCESS" in get_user_context("u_proc").roles  # 工艺工程师
    assert "DEPT_HEAD" in get_user_context("u_head_eq").roles  # 部门负责人
    assert get_user_context("u_head_hr").department == "人力资源部"  # 部门正确
    assert authenticate("u_head_eq2", "Test@12345") is not None  # 统一测试口令可登录


# ==================== T8.2 版本号与版本比较 ====================

def test_manifest_rejects_empty_version(tmp_path):  # 空版本号强制拒绝（PRD v0.17）
    bad = """
docs:
  - doc_id: D9
    title: t
    version: "   "
    status: 现行
    effective_date: "2025-01-01"
    supersedes: null
    equipment_model: []
    department: 设备部
    contact: 合成
    category: sop
    allowed_roles: [ALL]
    allowed_departments: []
    file_path: data/raw/x.pdf
"""
    path = tmp_path / "docs.yaml"  # 临时 manifest
    path.write_text(bad, encoding="utf-8")  # 写入
    with pytest.raises(KBError) as exc:  # 期望校验失败
        validate_manifest(str(path))  # 校验
    assert exc.value.code == MANIFEST_INVALID  # E17
    assert "version 不能为空" in "；".join(exc.value.detail["errors"])  # 明确提示


def test_version_compare_and_normalize():  # 版本比较（数值比较）与规范化
    assert upload_manager.compare_versions("2.0", "1.0") == 1  # 2.0 > 1.0
    assert upload_manager.compare_versions("1.10", "1.9") == 1  # 数值比较：1.10 > 1.9
    assert upload_manager.compare_versions("2.0", "2") == 0  # 末尾 0 等价
    assert upload_manager.normalize_version("v2.0") == "2.0"  # 去前导 v
    with pytest.raises(KBError):  # 非法版本号
        upload_manager.normalize_version("")  # 空
    with pytest.raises(KBError):  # 非法格式
        upload_manager.normalize_version("二版")  # 非数字点
    got = upload_manager.parse_doc_version_from_filename("SYN-001-v2.0.pdf")  # 文件名识别
    assert got == ("SYN-001", "2.0")  # 识别正确


# ==================== T8.3 历史意图与权限 ====================

def test_history_intent_keywords():  # 历史意图关键词识别
    assert detect_history_intent("贴片机旧版 E01 报警怎么处理") is True  # 包含“旧版”
    assert detect_history_intent("历史版本的焊线机参数是多少") is True  # 包含“历史版本”
    assert detect_history_intent("贴片机报 E01 报警怎么处理") is False  # 普通现行问题不误判


def test_a_node_history_permission(monkeypatch):  # 有权查 archived；无权走兜底 history_forbidden
    qu = QueryUnderstanding(rewritten_query="旧版贴片机 E01", equipment_models=[], model_explicit=False,
                            model_status="none", filter_models=[], history_intent=True)  # 历史意图结果
    monkeypatch.setattr(a_mod, "understand_query", lambda q, history=None: qu)  # 跳过 LLM
    op_state = {"question": "旧版贴片机 E01 报警怎么处理", "history": [], "user": UserContext("u_op", "李", "生产部", ["OPERATOR"])}  # 操作工
    out_op = NodeQueryUnderstand()(op_state)  # 执行 a 节点
    assert out_op["decision"] == "fallback" and out_op["gate_reason"] == "history_forbidden"  # 无权 → 兜底
    assert KBQueryWorkflow._route_after_a({"qu": qu, "decision": "fallback"}) == NODE_I  # 路由到兜底节点
    eng_state = {"question": "旧版贴片机 E01 报警怎么处理", "history": [], "user": _user("u_eng")}  # 设备工程师
    out_eng = NodeQueryUnderstand()(eng_state)  # 执行 a 节点
    assert out_eng["retrieval_status"] == "archived" and "decision" not in out_eng  # 有权 → 查 archived


def test_history_forbidden_fallback_text():  # 无权历史兜底文案
    out = build_fallback("history_forbidden", None, [], {}, question="旧版 E01 怎么处理")  # 构造兜底
    assert NOTICE_HISTORY_FORBIDDEN in out.stream_text  # 包含无权提示
    assert "未在现行文件中找到确切依据" not in out.stream_text  # 不混用普通无依据声明


def test_g_node_archived_disclaimer_and_citation(monkeypatch):  # 历史版本回答：首行声明 + 引用校验
    class _C:  # 假 chunk
        def __init__(self, content): self.content = content  # 保存文本
    class _LLM:  # 假 LLM
        def stream(self, messages):
            yield _C("按下急停按钮并清理供料器卡料。[贴片机作业标准 1.0 · 第3页]")  # 带有效引用
    monkeypatch.setattr(g_mod, "get_llm_client", lambda **kw: _LLM())  # 替换 LLM
    from processor.common.schemas import RetrievalHit  # 命中结构
    hit = RetrievalHit(chunk_id=1, content="按下急停按钮并清理供料器卡料。", doc_id="SYN-001", file_title="贴片机作业标准",
                       doc_version="1.0", page=3, page_end=3, section_title="3.2 E01 报警处理步骤", equipment_model=[], source_path="x.pdf")  # 归档片段
    events = []  # 事件收集
    state = {"reranked_docs": [hit], "qu": QueryUnderstanding("旧版 E01", [], False, "none", [], history_intent=True),
             "history": [], "question": "旧版 E01 报警怎么处理", "rrf_pool": [hit], "retrieval_status": "archived",
             "emit": lambda e, d: events.append((e, d)), "run_id": "r1"}  # 归档模式状态
    out = NodeAnswerOutput()(state)  # 执行 g 节点
    assert out["generation_status"] == "answered" and out["answer"].startswith(ARCHIVED_DISCLAIMER)  # 含已作废声明
    assert len(out["citations"]) == 1 and out["citations"][0]["doc_version"] == "1.0"  # 引用校验通过


# ==================== T8.4 上传 / 审核 / 归档切换 ====================

def test_upload_forbidden_roles_and_departments(tmp_env):  # 上传角色与部门限制
    op = UserContext("u_op", "李操作", "生产部", ["OPERATOR"])  # 操作工
    with pytest.raises(KBError) as e1:  # 非上传角色
        upload_manager.submit_upload("SYN-001-v3.0.pdf", b"%PDF-1.4 x", op, {})  # 操作工上传
    assert e1.value.code == UPLOAD_FORBIDDEN  # 403
    proc = UserContext("u_proc", "孙工艺", "工艺部", ["PROCESS"])  # 工艺部工程师
    with pytest.raises(KBError) as e2:  # 跨部门上传
        upload_manager.submit_upload("SYN-001-v3.0.pdf", b"%PDF-1.4 x", proc, {})  # 工艺部上传设备部文档
    assert e2.value.code == UPLOAD_FORBIDDEN  # 403


def test_upload_version_rules(tmp_env):  # 同版本幂等/冲突、低版本拒绝、待审核重复拒绝
    eng = _user("u_eng")  # 设备部工程师
    repo_pdf = Path("data/raw/SYN-001/SYN-001-v2.0.pdf")  # 仓库中现有 v2.0 文件
    assert repo_pdf.exists()  # 前置文件存在
    same = upload_manager.submit_upload("SYN-001-v2.0.pdf", repo_pdf.read_bytes(), eng, {})  # 同版本同内容
    assert same["status"] == "already_exists"  # 幂等跳过
    with pytest.raises(KBError) as e1:  # 同版本不同内容
        upload_manager.submit_upload("SYN-001-v2.0.pdf", b"%PDF-1.4 changed", eng, {})  # 内容不同
    assert e1.value.code == VERSION_CONFLICT  # 409 不覆盖
    with pytest.raises(KBError) as e2:  # 低于现行版本
        upload_manager.submit_upload("SYN-001-v1.5.pdf", b"%PDF-1.4 low", eng, {})  # 1.5 < 2.0
    assert e2.value.code == VERSION_TOO_LOW  # 409
    rec = upload_manager.submit_upload("SYN-001-v3.0.pdf", b"%PDF-1.4 v3", eng, {})  # 合法新版本上传
    assert rec["status"] == "pending_review" and rec["supersedes"] == "2.0"  # 进入待审核并继承旧版元数据
    with pytest.raises(KBError) as e3:  # 已有待审核记录
        upload_manager.submit_upload("SYN-001-v3.1.pdf", b"%PDF-1.4 v31", eng, {})  # 再次上传同文档
    assert e3.value.code == PENDING_EXISTS  # 409


def test_upload_new_doc_requires_metadata(tmp_env):  # 新文档缺元数据拒绝
    eng = _user("u_eng")  # 设备部工程师
    with pytest.raises(KBError) as e1:  # 缺 title/category/roles
        upload_manager.submit_upload("NEW-001-v1.0.pdf", b"%PDF-1.4 new", eng, {})  # 缺元数据
    assert e1.value.code == UPLOAD_INVALID  # 400
    rec = upload_manager.submit_upload("NEW-001-v1.0.pdf", b"%PDF-1.4 new", eng, {"title": "新文档", "category": "sop", "allowed_roles": "ALL"})  # 补全元数据
    assert rec["status"] == "pending_review" and rec["is_new_doc"] is True and rec["department"] == "设备部"  # 新文档待审核


def test_review_permissions_and_approve(tmp_env, monkeypatch):  # 审核：同部门 DEPT_HEAD、上传人≠审核人、通过后更新 manifest 并调用入库
    eng = _user("u_eng")  # 上传人：设备部工程师
    rec = upload_manager.submit_upload("SYN-001-v3.0.pdf", b"%PDF-1.4 v3 content", eng, {})  # 上传待审核
    head_eq = UserContext("u_head_eq", "钱主管", "设备部", ["DEPT_HEAD"])  # 设备部负责人
    head_pc = UserContext("u_head_pc", "吴主管", "工艺部", ["DEPT_HEAD"])  # 工艺部负责人（跨部门）
    pending = upload_manager.list_pending_reviews(head_eq)  # 本部门待审核
    assert len(pending) == 1 and pending[0]["upload_id"] == rec["upload_id"]  # 能看到
    with pytest.raises(KBError) as e1:  # 跨部门审核失败
        upload_manager.review_upload(rec["upload_id"], head_pc, "approve")  # 工艺部审设备部
    assert e1.value.code == REVIEW_FORBIDDEN  # 403
    called = {}  # 记录 mock 入库调用
    import processor.import_processor.pipeline as pipeline_mod  # 导入 pipeline 以便 monkeypatch
    def _fake_ingest(meta, **kw):  # 假入库函数
        called["doc_id"] = meta.doc_id; called["version"] = meta.version  # 记录参数
        return {"status": "ok", "pages": 1, "chunks": 2, "archived_old": 5, "activated": 2}  # 成功结果
    monkeypatch.setattr(pipeline_mod, "ingest_document", _fake_ingest)  # 替换真实入库（不连 Milvus/LLM）
    res = upload_manager.review_upload(rec["upload_id"], head_eq, "approve")  # 本部门负责人通过
    assert res["status"] == "approved" and res["supersedes"] == "2.0"  # 发布成功
    assert called == {"doc_id": "SYN-001", "version": "3.0"}  # 入库使用新版本
    metas = load_doc_metas()  # 校验更新后的 manifest
    current = [m for m in metas if m.doc_id == "SYN-001" and m.status == "现行"]  # 现行版本
    assert len(current) == 1 and current[0].version == "3.0" and current[0].supersedes == "2.0"  # 旧版置作废、新版现行
    old = [m for m in metas if m.doc_id == "SYN-001" and m.version == "2.0"]  # 旧版记录
    assert old and old[0].status == "作废"  # 旧版保留为作废（审计）


def test_self_review_forbidden_and_second_head_can_approve(tmp_env, monkeypatch):  # 上传人 ≠ 审核人（同部门主/副负责人）
    head_eq = UserContext("u_head_eq", "钱主管", "设备部", ["DEPT_HEAD"])  # 上传人（同时是部门负责人）
    head_eq2 = UserContext("u_head_eq2", "周主管", "设备部", ["DEPT_HEAD"])  # 同部门另一负责人
    rec = upload_manager.submit_upload("SYN-001-v3.0.pdf", b"%PDF-1.4 v3 head", head_eq, {})  # 负责人自己上传
    assert upload_manager.list_pending_reviews(head_eq) == []  # 自己的上传不展示给自己
    with pytest.raises(KBError) as e1:  # 自审拒绝
        upload_manager.review_upload(rec["upload_id"], head_eq, "approve")  # 自审
    assert e1.value.code == REVIEW_FORBIDDEN  # 403
    import processor.import_processor.pipeline as pipeline_mod  # 导入 pipeline
    monkeypatch.setattr(pipeline_mod, "ingest_document", lambda meta, **kw: {"status": "ok", "pages": 1, "chunks": 1, "archived_old": 0, "activated": 1})  # 假入库
    ok = upload_manager.review_upload(rec["upload_id"], head_eq2, "reject", reason="文件不清晰")  # 另一负责人驳回
    assert ok["status"] == "rejected" and ok["reason"] == "文件不清晰"  # 驳回成功


def test_activate_version_archives_old_chunks():  # 切换：旧版归档 archived（不删除旧版），新版激活 active
    class _FakeStore:  # 假向量库（记录调用）
        kind = "milvus"  # 实现标识
        def __init__(self): self.calls = []  # 调用记录
        def eq_expr(self, field, value): return f'{field} == "{value}"'  # Milvus 风格等值表达式
        def archive_doc(self, doc_id, keep_version=None):
            self.calls.append(("archive", doc_id, keep_version)); return 4  # 返回归档 4 条
        def delete_rows(self, filter_expr):
            self.calls.append(("delete_rows", filter_expr)); return 1  # 返回清理 1 条（同版本旧残留）
        def upsert_rows(self, chunks, dense, sparse):
            self.calls.append(("upsert", [c.status for c in chunks])); return len(chunks)  # 返回写入条数
    chunk = Chunk(chunk_key="SYN-001:3.0:1", index=1, doc_id="SYN-001", file_title="贴片机作业标准", doc_version="3.0",
                  status="staging", effective_date="2026-12-22", content="内容", page=1, page_end=1, section_title="1",
                  parent_title="1", part=1, equipment_model=["贴片机 SMT-800"], department="设备部", acl_roles=["ALL"],
                  acl_departments=[], chunk_strategy="structure", source_path="x.pdf")  # 新版本切片
    store = _FakeStore()  # 假存储
    out = index_writer.activate_version(store, "SYN-001", "3.0", [chunk], [[0.1] * 1024], [{1: 0.5}])  # 执行切换
    assert out["archived_old"] == 4 and out["activated"] == 1  # 归档 4 条旧版、激活 1 条新版
    assert ("archive", "SYN-001", "3.0") in store.calls  # 调用了归档（保留新版本 3.0）
    assert ("upsert", ["active"]) in store.calls  # 新版本被置为 active
    assert not any(c[0] == "delete_doc" for c in store.calls)  # 不再整 doc 删除旧版本


def test_query_service_history_pdf_permission(monkeypatch):  # 历史版本 PDF：OPERATOR 403，ENGINEER 可访问
    from processor.common.schemas import DocMeta  # 文档登记
    from web.api import query_service as qs  # 查询服务模块
    current = DocMeta("SYN-001", "贴片机作业标准", "2.0", "现行", "2025-06-01", "1.0", ["贴片机 SMT-800"], "设备部",
                      "设备部-张工（合成）", "sop", ["ALL"], [], "data/raw/SYN-001/SYN-001-v2.0.pdf", "合成")  # 现行版
    retired = DocMeta("SYN-001", "贴片机作业标准", "1.0", "作废", "2024-01-01", None, ["贴片机 SMT-800"], "设备部",
                      "设备部-张工（合成）", "sop", ["ALL"], [], "data/raw/SYN-001/SYN-001-v1.0.pdf", "合成")  # 作废版
    monkeypatch.setattr(qs, "load_doc_metas", lambda: [current, retired])  # 替换 manifest 读取
    op = UserContext("u_op", "李操作", "生产部", ["OPERATOR"])  # 操作工
    eng = UserContext("u_eng", "张工", "设备部", ["ENGINEER"])  # 设备工程师
    assert qs._get_doc_meta_or_raise("SYN-001", op).version == "2.0"  # 现行版按 ACL 可访问
    with pytest.raises(HTTPException) as e1:  # 操作工访问历史版本
        qs._get_doc_meta_or_raise("SYN-001", op, version="1.0")  # 历史版本
    assert e1.value.status_code == 403  # 403
    assert qs._get_doc_meta_or_raise("SYN-001", eng, version="1.0").version == "1.0"  # 工程师可访问历史版本


# ==================== v0.18 方案 B：版本候选自动提取 ====================

def _cover_pdf_bytes(lines: list[str]) -> bytes:  # 生成带封面文字的临时 PDF 字节
    import pymupdf  # 本地 PDF 库
    doc = pymupdf.open()  # 新建 PDF
    page = doc.new_page()  # 一页
    y = 60  # 起始基线
    for line in lines:  # 逐行写封面文字
        page.insert_text((50, y), line, fontname="china-s", fontsize=12)  # 中文文本
        y += 24  # 下移
    data = doc.tobytes()  # 导出字节
    doc.close()  # 关闭
    return data  # 返回


def test_version_detector_cover_and_title_match():  # 封面文件编号/版本/日期 与 标题匹配
    from processor.import_processor import version_detector  # 版本候选识别模块
    metas = load_doc_metas()  # 现有文档登记
    data = _cover_pdf_bytes(["文件编号：SYN-001", "版本号：3.0", "生效日期：2026-01-01", "贴片机作业标准"])  # 封面信息
    cand = version_detector.detect_upload_candidates("扫描上传文件.pdf", data, metas)  # 文件名无信息，靠封面
    assert cand["doc_id"] == "SYN-001" and cand["doc_id_source"] == "pdf_doc_no"  # 文件编号匹配 doc_id
    assert cand["version"] == "3.0" and cand["version_source"] == "pdf_cover"  # 封面版本
    assert cand["effective_date"] == "2026-01-01"  # 生效日期
    data2 = _cover_pdf_bytes(["贴片机作业标准", "版本：第2版"])  # 无文件编号，仅标题 + 第2版
    cand2 = version_detector.detect_upload_candidates("新文件.pdf", data2, metas)  # 识别
    assert cand2["doc_id"] == "SYN-001" and cand2["doc_id_source"] == "title_match"  # 标题相似匹配
    assert cand2["version"] == "3.0" or cand2["version"] == "2.0"  # 第2版 → 2.0（不高于现行版由上传校验拒绝）
    assert "第2版" in cand2["version_label"]  # 保留原始标签
    data3 = _cover_pdf_bytes(["贴片机作业标准", "版次：Rev.B"])  # 字母版次
    cand3 = version_detector.detect_upload_candidates("新文件.pdf", data3, metas)  # 识别
    assert cand3["version"] == "" and "Rev.B" in cand3["version_label"]  # 字母版次不自动转数字，需手工填
    assert "手工填写版本号" in cand3["message"]  # 提示手工填写


def test_upload_auto_extracts_version_from_cover(tmp_env):  # 方案 B：无版本文件名也能从封面自动识别
    eng = _user("u_eng")  # 设备部工程师
    data = _cover_pdf_bytes(["文件编号：SYN-001", "版本号：3.0", "贴片机作业标准"])  # 文件名无版本
    rec = upload_manager.submit_upload("贴片机作业标准.pdf", data, eng, {})  # 不填表单
    assert rec["status"] == "pending_review" and rec["doc_id"] == "SYN-001" and rec["version"] == "3.0"  # 自动识别成功
    assert rec["version_source"] == "pdf_cover" and rec["version_label"] == "3.0"  # 来源与标签记录
    preview = upload_manager.preview_upload("贴片机作业标准.pdf", data, eng)  # 预览接口
    assert preview["doc_id"] == "SYN-001" and preview["version"] == "3.0"  # 候选正确


def test_upload_no_version_requires_manual(tmp_env, monkeypatch):  # 封面/文件名都没有版本 → 提示手工填写（不自动生成）
    eng = _user("u_eng")  # 设备部工程师
    data = _cover_pdf_bytes(["贴片机作业标准", "这是正文没有版本信息"])  # 无版本号
    with pytest.raises(KBError) as exc:  # 应拒绝并要求手工填写
        upload_manager.submit_upload("任意文件.pdf", data, eng, {})  # 未填 version
    assert exc.value.code == UPLOAD_INVALID and "版本号" in exc.value.message  # 400 提示版本号
    rec = upload_manager.submit_upload("任意文件.pdf", data, eng, {"doc_id": "SYN-001", "version": "3.0"})  # 手工填写后通过
    assert rec["status"] == "pending_review" and rec["version_source"] == "manual"  # 来源 manual
