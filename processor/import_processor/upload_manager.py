"""文档上传与审核管理（upload_manager.py，PRD v0.17 §5.3.3 / SPEC §7.8 T8.1–T8.4）。

流程：
1) 归属部门人员上传 PDF（角色 ∈ UPLOAD_ROLES）→ 自动从文件名/表单取 doc_id 与 version →
   生成待审核记录（status=pending_review，存 data/uploads/<upload_id>.json，PDF 存 data/uploads/<upload_id>/），
   不写 manifest、不进向量库；
2) 同部门 DEPT_HEAD（且上传人 ≠ 审核人）查看本部门待审核列表；
3) 通过并发布：保存 PDF 到 data/raw/<doc_id>/<doc_id>-v<version>.pdf → 更新 manifest（旧现行→作废、新版本现行、
   supersedes=旧版本号）→ 入库（staging → 旧 active 归档 archived → 新 active）；任一步失败回滚 manifest；
4) 驳回：记录原因，不发布；
5) 规则：版本号强制非空且为数字点格式；同版本同内容幂等跳过、内容不同拒绝（不覆盖）；低于现行版拒绝；
   同一文档已有待审核记录拒绝重复提交。
"""
from __future__ import annotations  # 延迟类型解析

import hashlib  # 文件 SHA-256（同版本内容比对）
import json  # 上传记录 JSON
import re  # 文件名 / 版本号解析
import uuid  # 生成 upload_id
from datetime import datetime, timezone  # 时间戳
from pathlib import Path  # 路径处理
from typing import Any, Optional  # 类型注解

from config.app_config import app_config  # 配置（raw_dir / upload_dir / manifest_path）
from config.auth_config import auth_config  # 角色配置（UPLOAD_ROLES / REVIEW_ROLES）
from processor.common.constants import (  # 常量
    DOC_STATUS_CURRENT, KNOWN_CATEGORIES, UPLOAD_STATUS_APPROVED, UPLOAD_STATUS_PENDING, UPLOAD_STATUS_REJECTED,
)
from processor.common.error_codes import (  # 错误码
    INGEST_FAILED, KBError, PENDING_EXISTS, REVIEW_FORBIDDEN, UPLOAD_FORBIDDEN, UPLOAD_INVALID, UPLOAD_NOT_FOUND,
    VERSION_CONFLICT, VERSION_TOO_LOW,
)
from processor.common.schemas import DocMeta, UserContext  # 数据结构
from processor.import_processor import manifest_writer, version_detector  # manifest 回写与快照 / 版本候选识别
from processor.import_processor.validators.manifest_validator import load_doc_metas  # 读取全部版本登记

_FILENAME_RE = re.compile(  # 文件名命名规范：<doc_id>-v<version>.pdf（如 SYN-001-v2.0.pdf）
    r"^(?P<doc_id>[A-Za-z]+-\d+)[_\- ]?[vV]?(?P<version>\d+(?:\.\d+)*)\.pdf$"
)
_VERSION_RE = re.compile(r"^\d+(?:\.\d+)*$")  # 版本号：数字与点（如 1.0 / 2.0 / 1.10）
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")  # 生效日期 YYYY-MM-DD


def _now_iso() -> str:  # 当前 UTC 时间（ISO8601）
    return datetime.now(timezone.utc).isoformat()  # 带时区


def _today() -> str:  # 当前日期 YYYY-MM-DD
    return datetime.now().strftime("%Y-%m-%d")  # 本地日期


def _uploads_dir() -> Path:  # 待审核区根目录
    return Path(app_config.upload_dir)  # 默认 data/uploads


def _sha256_bytes(data: bytes) -> str:  # 计算字节串 SHA-256
    return hashlib.sha256(data).hexdigest()  # 十六进制


def _sha256_file(path: Path) -> str:  # 计算文件 SHA-256（不存在返回空串）
    if not path.exists():  # 文件不存在
        return ""  # 返回空串（调用方视为不同内容）
    return _sha256_bytes(path.read_bytes())  # 读取并计算


def parse_doc_version_from_filename(filename: str) -> tuple[str, str]:  # 从文件名识别 (doc_id, version)
    name = Path(str(filename or "")).name  # 只取文件名部分
    m = _FILENAME_RE.match(name)  # 正则匹配
    if not m:  # 不符合命名规范
        return "", ""  # 返回空（由表单补填）
    return m.group("doc_id").upper(), m.group("version")  # 返回规范化的 doc_id 与版本号


def normalize_version(raw: Any) -> str:  # 规范化并校验版本号（去空格、去前导 v、必须为数字点格式）
    text = str(raw or "").strip()  # 去首尾空白
    if text[:1] in ("v", "V"):  # 允许 v2.0 写法
        text = text[1:]  # 去掉前导 v
    if not text or not _VERSION_RE.match(text):  # 空或格式不对
        raise KBError(UPLOAD_INVALID, f"版本号必须非空且为数字点格式（如 1.0、2.0），实际：{raw!r}")  # E20
    return text  # 返回规范化版本号


def version_key(version: str) -> tuple[int, ...]:  # 版本号转可比较元组（数值比较，1.10 > 1.9）
    nums = [int(x) for x in normalize_version(version).split(".")]  # 拆成整数
    while len(nums) > 1 and nums[-1] == 0:  # 去掉末尾 0（2.0 == 2）
        nums.pop()  # 去掉
    return tuple(nums)  # 返回元组


def compare_versions(a: str, b: str) -> int:  # 比较两个版本号：a<b 返回 -1，相等 0，a>b 返回 1
    ka, kb = version_key(a), version_key(b)  # 转可比较元组
    n = max(len(ka), len(kb))  # 对齐长度
    ka = ka + (0,) * (n - len(ka))  # 补 0
    kb = kb + (0,) * (n - len(kb))  # 补 0
    return (ka > kb) - (ka < kb)  # 返回 -1/0/1


def _parse_list(raw: Any) -> list[str]:  # 解析表单里的列表字段（支持逗号/中文逗号分隔字符串或列表）
    if raw is None:  # 空
        return []  # 空列表
    if isinstance(raw, (list, tuple)):  # 已是列表
        return [str(x).strip() for x in raw if str(x).strip()]  # 清洗
    parts = re.split(r"[,，;；\s]+", str(raw))  # 按逗号/空白拆分
    return [p.strip() for p in parts if p.strip()]  # 去空


def _upload_record_path(upload_id: str) -> Path:  # 审核记录 JSON 路径
    return _uploads_dir() / f"{upload_id}.json"  # data/uploads/<upload_id>.json


def _save_record(record: dict[str, Any]) -> None:  # 原子写入审核记录
    root = _uploads_dir()  # 目录
    root.mkdir(parents=True, exist_ok=True)  # 确保存在
    path = _upload_record_path(record["upload_id"])  # 目标文件
    tmp = path.with_suffix(".json.tmp")  # 临时文件
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")  # 写临时文件
    tmp.replace(path)  # 原子替换


def load_record(upload_id: str) -> Optional[dict[str, Any]]:  # 读取单条审核记录（不存在返回 None）
    path = _upload_record_path(upload_id)  # 路径
    if not path.exists():  # 不存在
        return None  # 返回 None
    try:  # 解析 JSON
        return json.loads(path.read_text(encoding="utf-8"))  # 返回字典
    except Exception:  # 损坏记录
        return None  # 视为不存在


def _all_records() -> list[dict[str, Any]]:  # 读取全部审核记录
    root = _uploads_dir()  # 目录
    if not root.exists():  # 不存在
        return []  # 空
    out: list[dict[str, Any]] = []  # 结果
    for path in sorted(root.glob("*.json")):  # 遍历 JSON 文件
        try:  # 容错解析
            out.append(json.loads(path.read_text(encoding="utf-8")))  # 收集
        except Exception:  # 跳过坏文件
            continue  # 继续
    return out  # 返回列表


def _current_meta(doc_id: str, metas: list[DocMeta]) -> Optional[DocMeta]:  # 取某文档当前现行版本
    for m in metas:  # 遍历
        if m.doc_id == doc_id and m.status == DOC_STATUS_CURRENT:  # 命中现行
            return m  # 返回
    return None  # 无现行


def _has_pending(doc_id: str, exclude_upload_id: Optional[str] = None) -> bool:  # 是否存在同文档待审核记录
    for rec in _all_records():  # 遍历记录
        if rec.get("status") == UPLOAD_STATUS_PENDING and rec.get("doc_id") == doc_id and rec.get("upload_id") != exclude_upload_id:  # 待审核且同文档
            return True  # 存在
    return False  # 不存在


def submit_upload(  # 上传文档/新版本 → 生成待审核记录（不写 manifest、不进向量库）
    filename: str,  # 原始文件名
    data: bytes,  # PDF 字节内容
    uploader: UserContext,  # 上传人（实时读取的用户上下文）
    form: Optional[dict[str, Any]] = None,  # 表单字段（可选 doc_id/version/title/category/...）
) -> dict[str, Any]:  # 返回待审核记录摘要
    form = form or {}  # 空表单兜底
    if not role_allowed(uploader, auth_config.upload_roles):  # 上传角色校验
        raise KBError(UPLOAD_FORBIDDEN, "当前账号无上传权限（需要 ENGINEER/PROCESS/FUNC/HR/DEPT_HEAD 且限本部门）")  # 403
    safe_name = Path(str(filename or "")).name  # 只保留文件名，防路径穿越
    if not safe_name.lower().endswith(".pdf") or not data:  # 必须是非空 PDF
        raise KBError(UPLOAD_INVALID, "上传文件必须是非空 PDF")  # 400
    sha = _sha256_bytes(data)  # 新文件 SHA-256
    try:  # 读取 manifest 全部版本
        metas = load_doc_metas()  # 全部条目（含作废）
    except KBError:  # manifest 本身异常
        raise  # 透传 E17
    # ===== 方案 B：文件名 + PDF 封面前 3 页自动提取候选（识别不到才手工填写）=====
    cand = version_detector.detect_upload_candidates(safe_name, data, metas)  # 自动候选（doc_id/version/label/source/date/title）
    form_doc = str(form.get("doc_id") or "").strip().upper()  # 表单手工填写的 doc_id（优先）
    form_ver_raw = str(form.get("version") or "").strip()  # 表单手工填写的版本号（优先）
    doc_id = (form_doc or str(cand.get("doc_id") or "")).strip().upper()  # 表单 > 自动候选
    if not doc_id:  # 缺 doc_id
        raise KBError(UPLOAD_INVALID, "无法识别文档编号 doc_id，请按 <doc_id>-v<version>.pdf 命名或在表单填写")  # 400
    if not re.match(r"^[A-Za-z]+-\d+$", doc_id):  # doc_id 规范（如 SYN-001）
        raise KBError(UPLOAD_INVALID, f"doc_id 格式应为 <字母>-<数字>（如 SYN-001），实际：{doc_id}")  # 400
    doc_id_source = "manual" if form_doc else str(cand.get("doc_id_source") or "auto")  # doc_id 来源（审计）
    if form_ver_raw:  # 表单给了版本号
        version = normalize_version(form_ver_raw)  # 校验并规范化
        version_source = "manual" if form_ver_raw.lstrip("vV") != str(cand.get("version") or "") else str(cand.get("version_source") or "manual")  # 与自动候选相同则保留自动来源
    else:  # 未手工填写 → 使用自动候选
        cand_version = str(cand.get("version") or "")  # 自动候选版本
        if not cand_version:  # 文件名/封面均未识别到版本号
            raise KBError(UPLOAD_INVALID, "未识别到版本号（文件名与封面均未找到），请手工填写 version")  # 400（方案 B 手工兜底）
        version = normalize_version(cand_version)  # 规范化
        version_source = str(cand.get("version_source") or "pdf_cover")  # 来源 filename / pdf_cover
    version_label = str(cand.get("version_label") or "")  # 原始版本写法（如 Rev.B / 第2版），审计展示用
    same_doc = [m for m in metas if m.doc_id == doc_id]  # 该 doc_id 已有版本
    current = _current_meta(doc_id, metas)  # 当前现行版本
    if same_doc:  # 已有文档 → 升级新版本
        if current is None:  # 无现行版本（异常状态）
            raise KBError(UPLOAD_INVALID, f"文档 {doc_id} 没有现行版本，无法自动升级，请先修复文档清单")  # 400
        if uploader.department != current.department:  # 只能上传本部门文档
            raise KBError(UPLOAD_FORBIDDEN, f"只能上传本部门（{current.department}）文档，当前部门：{uploader.department}")  # 403
        existing = next((m for m in same_doc if m.version == version), None)  # 同版本已存在？
        if existing is not None:  # 同版本重传规则
            old_sha = _sha256_file(Path(existing.file_path))  # 已有文件哈希
            if old_sha and old_sha == sha:  # 文件内容完全相同 → 幂等跳过
                return {"status": "already_exists", "doc_id": doc_id, "version": version, "message": "已存在相同版本且内容一致（幂等跳过）"}  # 不生成新记录
            raise KBError(VERSION_CONFLICT, f"{doc_id} 版本 {version} 已存在且内容不同（同版本不覆盖，请提升版本号）")  # 409
        if compare_versions(version, current.version) <= 0:  # 低于或等于现行版本
            raise KBError(VERSION_TOO_LOW, f"版本 {version} 低于或等于现行版本 {current.version}，拒绝上传")  # 409
        if _has_pending(doc_id):  # 已有待审核记录
            raise KBError(PENDING_EXISTS, f"文档 {doc_id} 已有待审核记录，请等待审核完成或驳回后再提交")  # 409
        # 继承旧版元数据
        title = current.title  # 标题
        department = current.department  # 归属部门
        contact = current.contact  # 联系人
        category = current.category  # 类别
        equipment_model = list(current.equipment_model)  # 型号数组
        allowed_roles = list(current.allowed_roles)  # 角色 ACL
        allowed_departments = list(current.allowed_departments)  # 部门 ACL
        supersedes = current.version  # 替代现行版本
        is_new_doc = False  # 非新文档
    else:  # 新文档
        if _has_pending(doc_id):  # 同 doc_id 待审核
            raise KBError(PENDING_EXISTS, f"文档 {doc_id} 已有待审核记录")  # 409
        title = str(form.get("title") or cand.get("title") or "").strip()  # 新文档标题（表单优先，其次封面识别）
        category = str(form.get("category") or "").strip()  # 新文档类别
        allowed_roles = _parse_list(form.get("allowed_roles"))  # 角色 ACL
        allowed_departments = _parse_list(form.get("allowed_departments"))  # 部门 ACL
        equipment_model = _parse_list(form.get("equipment_model"))  # 型号数组
        if not title:  # 缺标题
            raise KBError(UPLOAD_INVALID, "新文档必须填写 title")  # 400
        if category not in KNOWN_CATEGORIES:  # 类别合法
            raise KBError(UPLOAD_INVALID, f"category 必须为 {KNOWN_CATEGORIES} 之一")  # 400
        if not allowed_roles:  # ACL 必填
            raise KBError(UPLOAD_INVALID, "新文档必须填写 allowed_roles（全员可读填 ALL）")  # 400
        department = uploader.department  # 新文档归属部门 = 上传人部门
        contact = str(form.get("contact") or f"{uploader.department}-{uploader.name}（合成）").strip()  # 合成联系人
        supersedes = None  # 新文档无替代
        is_new_doc = True  # 标记新文档
    effective_date = str(form.get("effective_date") or cand.get("effective_date") or _today()).strip()  # 生效日期（表单 > 封面识别 > 当天）
    if not _DATE_RE.match(effective_date):  # 日期格式
        raise KBError(UPLOAD_INVALID, "effective_date 必须为 YYYY-MM-DD")  # 400
    upload_id = uuid.uuid4().hex[:16]  # 上传编号
    raw_path = f"{app_config.raw_dir}/{doc_id}/{doc_id}-v{version}.pdf".replace("\\", "/")  # 发布后的原始 PDF 相对路径
    rec_dir = _uploads_dir() / upload_id  # 该上传的存储目录
    rec_dir.mkdir(parents=True, exist_ok=True)  # 创建目录
    stored_path = rec_dir / safe_name  # 待审核区保存的文件
    stored_path.write_bytes(data)  # 写文件
    record: dict[str, Any] = {  # 待审核记录
        "upload_id": upload_id, "doc_id": doc_id, "version": version,  # 标识
        "title": title, "department": department, "contact": contact, "category": category,  # 元数据
        "effective_date": effective_date, "supersedes": supersedes,  # 生效日期与替代版本
        "equipment_model": equipment_model, "allowed_roles": allowed_roles, "allowed_departments": allowed_departments,  # 型号与 ACL
        "file_path": raw_path, "source": f"管理页上传（{uploader.name}）",  # 发布路径与来源
        "original_filename": safe_name, "stored_path": str(stored_path).replace("\\", "/"), "sha256": sha,  # 文件信息
        "version_label": version_label, "version_source": version_source, "doc_id_source": doc_id_source,  # 版本/编号来源（审计）
        "uploader_id": uploader.user_id, "uploader_name": uploader.name, "uploader_department": uploader.department,  # 上传人
        "uploaded_at": _now_iso(), "status": UPLOAD_STATUS_PENDING,  # 状态待审核
        "is_new_doc": is_new_doc,  # 是否新文档
        "reviewer_id": None, "reviewer_name": None, "reviewed_at": None, "reject_reason": None,  # 审核信息占位
    }
    _save_record(record)  # 落盘记录
    return record  # 返回记录


def preview_upload(filename: str, data: bytes, uploader: UserContext) -> dict[str, Any]:  # 上传前预览：自动提取 doc_id/版本/标题/日期候选（不写盘）
    if not role_allowed(uploader, auth_config.upload_roles):  # 上传角色校验
        raise KBError(UPLOAD_FORBIDDEN, "当前账号无上传权限")  # 403
    safe_name = Path(str(filename or "")).name  # 只取文件名
    if not safe_name.lower().endswith(".pdf") or not data:  # 必须是非空 PDF
        raise KBError(UPLOAD_INVALID, "上传文件必须是非空 PDF")  # 400
    try:  # 读取 manifest 用于匹配已有文档
        metas = load_doc_metas()  # 全部条目
    except KBError:  # manifest 异常
        metas = []  # 退化：仍返回文件名/封面候选
    return version_detector.detect_upload_candidates(safe_name, data, metas)  # 返回候选（含 message 提示）


def role_allowed(user: UserContext, roles: Any) -> bool:  # 用户是否具备给定角色集合中的任一角色
    allowed = {str(r).strip().upper() for r in roles}  # 规范化角色集合
    return bool({str(r).strip().upper() for r in (user.roles or [])} & allowed)  # 交集非空


def list_pending_reviews(reviewer: UserContext) -> list[dict[str, Any]]:  # 审核人查看本部门待审核列表（排除本人上传）
    if not role_allowed(reviewer, auth_config.review_roles):  # 审核角色校验
        raise KBError(REVIEW_FORBIDDEN, "当前账号无审核权限（需要同部门 DEPT_HEAD）")  # 403
    items: list[dict[str, Any]] = []  # 结果
    for rec in _all_records():  # 遍历待审核区
        if rec.get("status") != UPLOAD_STATUS_PENDING:  # 只看待审核
            continue  # 跳过
        if rec.get("department") != reviewer.department:  # 只展示本部门
            continue  # 跳过
        if rec.get("uploader_id") == reviewer.user_id:  # 上传人 ≠ 审核人（四眼原则）
            continue  # 本人上传不展示给本人审核
        items.append({  # 脱敏后的摘要字段
            "upload_id": rec.get("upload_id"), "doc_id": rec.get("doc_id"), "version": rec.get("version"),  # 标识
            "title": rec.get("title"), "department": rec.get("department"), "category": rec.get("category"),  # 元数据
            "is_new_doc": rec.get("is_new_doc"), "current_version": rec.get("supersedes"),  # 是否新文档 / 当前现行版
            "uploader_id": rec.get("uploader_id"), "uploader_name": rec.get("uploader_name"),  # 上传人
            "uploaded_at": rec.get("uploaded_at"), "file_name": rec.get("original_filename"),  # 时间与文件名
            "sha256": rec.get("sha256"), "effective_date": rec.get("effective_date"),  # 校验与生效日期
            "allowed_roles": rec.get("allowed_roles"), "allowed_departments": rec.get("allowed_departments"),  # ACL
        })
    return items  # 返回列表


def review_upload(  # 审核：approve 通过并发布 / reject 驳回
    upload_id: str,  # 待审核记录编号
    reviewer: UserContext,  # 审核人
    action: str,  # approve / reject
    reason: str = "",  # 驳回原因（reject 时用）
) -> dict[str, Any]:  # 返回处理结果
    if not role_allowed(reviewer, auth_config.review_roles):  # 审核角色
        raise KBError(REVIEW_FORBIDDEN, "当前账号无审核权限（需要同部门 DEPT_HEAD）")  # 403
    rec = load_record(upload_id)  # 读取记录
    if rec is None:  # 不存在
        raise KBError(UPLOAD_NOT_FOUND, f"待审核记录不存在：{upload_id}")  # 404
    if rec.get("status") != UPLOAD_STATUS_PENDING:  # 已处理
        raise KBError(UPLOAD_INVALID, f"记录 {upload_id} 已处理（状态：{rec.get('status')}），不能重复审核")  # 400
    if rec.get("department") != reviewer.department:  # 跨部门审核
        raise KBError(REVIEW_FORBIDDEN, f"只能审核本部门（{reviewer.department}）文档")  # 403
    if rec.get("uploader_id") == reviewer.user_id:  # 上传人自审
        raise KBError(REVIEW_FORBIDDEN, "上传人不能审核自己上传的文档（上传人 ≠ 审核人）")  # 403
    now = _now_iso()  # 当前时间
    if action == "reject":  # 驳回
        rec.update({"status": UPLOAD_STATUS_REJECTED, "reviewer_id": reviewer.user_id, "reviewer_name": reviewer.name, "reviewed_at": now, "reject_reason": (reason or "未填写原因").strip()})  # 记录驳回信息
        _save_record(rec)  # 落盘
        return {"upload_id": upload_id, "status": UPLOAD_STATUS_REJECTED, "reason": rec["reject_reason"]}  # 返回
    if action != "approve":  # 未知动作
        raise KBError(UPLOAD_INVALID, f"未知审核动作：{action}")  # 400
    # ===== 通过并发布 =====
    try:  # 重新校验 manifest 当前状态（可能有并发变化）
        metas = load_doc_metas()  # 全部条目
    except KBError:  # manifest 异常
        raise  # 透传
    same_doc = [m for m in metas if m.doc_id == rec["doc_id"]]  # 该文档已有版本
    current = _current_meta(rec["doc_id"], metas)  # 当前现行版本
    if same_doc:  # 已有文档：再次校验版本规则
        if current is None:  # 无现行版本
            raise KBError(UPLOAD_INVALID, f"文档 {rec['doc_id']} 当前无现行版本，无法发布")  # 400
        if any(m.version == rec["version"] for m in same_doc):  # 同版本已存在（并发/人工改动）
            raise KBError(VERSION_CONFLICT, f"{rec['doc_id']} 版本 {rec['version']} 已存在（同版本不覆盖）")  # 409
        if compare_versions(rec["version"], current.version) <= 0:  # 版本未升高
            raise KBError(VERSION_TOO_LOW, f"版本 {rec['version']} 不高于现行版本 {current.version}，拒绝发布")  # 409
    stored = Path(rec["stored_path"])  # 待审核区文件
    if not stored.exists():  # 文件丢失
        raise KBError(UPLOAD_INVALID, "待审核 PDF 文件不存在，无法发布")  # 400
    target = Path(rec["file_path"])  # 发布后的原 PDF 路径
    target.parent.mkdir(parents=True, exist_ok=True)  # 确保目录存在
    existed_before = target.exists()  # 记录发布前是否已存在（回滚用）
    target.write_bytes(stored.read_bytes())  # 复制 PDF 到 data/raw
    manifest_raw = manifest_writer.snapshot_manifest()  # 备份 manifest 文本（回滚用）
    meta = DocMeta(  # 构造新版本 DocMeta（供入库使用）
        doc_id=rec["doc_id"], title=rec["title"], version=rec["version"], status=DOC_STATUS_CURRENT,  # 基本标识
        effective_date=rec["effective_date"], supersedes=current.version if current else None,  # 生效与替代关系
        equipment_model=list(rec.get("equipment_model") or []), department=rec["department"],  # 型号与部门
        contact=rec["contact"], category=rec["category"],  # 联系人与类别
        allowed_roles=list(rec.get("allowed_roles") or []), allowed_departments=list(rec.get("allowed_departments") or []),  # ACL
        file_path=rec["file_path"], source=rec.get("source") or "管理页上传",  # 文件路径与来源
        version_label=rec.get("version_label") or "", version_source=rec.get("version_source") or "",  # 原始版本标签与来源（审计）
    )
    old_current: Optional[str] = None  # 被替代的旧版本
    try:  # 更新 manifest + 入库（失败回滚）
        entry_dict = {  # 写入 manifest 的字段
            "doc_id": meta.doc_id, "title": meta.title, "version": meta.version, "status": DOC_STATUS_CURRENT,  # 标识
            "effective_date": meta.effective_date, "supersedes": meta.supersedes,  # 版本关系
            "equipment_model": meta.equipment_model, "department": meta.department, "contact": meta.contact,  # 元数据
            "category": meta.category, "allowed_roles": meta.allowed_roles, "allowed_departments": meta.allowed_departments,  # ACL
            "file_path": meta.file_path, "source": meta.source,  # 文件与来源
            "version_label": meta.version_label, "version_source": meta.version_source,  # 版本原始标签与来源（可选）
        }
        old_current = manifest_writer.register_new_version(entry_dict)  # 旧现行→作废、新版本现行（内部校验，失败自动回滚）
        from processor.import_processor.pipeline import ingest_document  # 延迟导入（避免循环依赖）
        result = ingest_document(meta)  # 执行入库（解析→切块→向量化→staging→归档旧版→新版 active）
        if result.get("status") != "ok":  # 入库失败
            raise KBError(INGEST_FAILED, f"入库失败：{result.get('error_code')} {result.get('error')}")  # 抛出以触发回滚
    except Exception as exc:  # 任一步失败：回滚 manifest 与新写入的 PDF
        manifest_writer.restore_manifest(manifest_raw)  # 恢复 manifest
        if not existed_before:  # 发布前不存在的新文件
            try:  # 尽力删除
                target.unlink(missing_ok=True)  # 删除新写入的 PDF
            except Exception:  # 忽略清理异常
                pass  # 继续
        if isinstance(exc, KBError):  # 已是业务错误
            raise  # 透传
        raise KBError(INGEST_FAILED, f"审核发布失败：{exc}") from exc  # 包装 E18
    rec.update({  # 记录审核通过信息
        "status": UPLOAD_STATUS_APPROVED, "reviewer_id": reviewer.user_id, "reviewer_name": reviewer.name,  # 审核人与状态
        "reviewed_at": now, "approved_supersedes": old_current,  # 时间与被替代版本
        "ingest_summary": {k: result.get(k) for k in ("pages", "chunks", "archived_old", "activated")},  # 入库摘要
    })
    _save_record(rec)  # 落盘
    return {"upload_id": upload_id, "status": UPLOAD_STATUS_APPROVED, "doc_id": rec["doc_id"], "version": rec["version"], "supersedes": old_current}  # 返回结果


__all__ = [  # 对外导出
    "parse_doc_version_from_filename", "normalize_version", "compare_versions", "submit_upload",
    "preview_upload", "list_pending_reviews", "review_upload", "load_record",
]
