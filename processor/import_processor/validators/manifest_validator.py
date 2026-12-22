"""manifest 校验器（manifest_validator）：实现 E17 全量校验规则。

校验对象：manifests/docs.yaml 中的每一条文档登记 + config/users.yaml 中出现的角色/部门。
校验失败统一抛 KBError(MANIFEST_INVALID)，detail["errors"] 列出全部问题（doc_id + field + reason）。
"""
from __future__ import annotations  # 延迟类型解析

import re  # 校验日期格式
from pathlib import Path  # 路径处理
from typing import Any, Optional  # 类型注解

import yaml  # 解析 YAML

from config.app_config import app_config  # 默认 manifest / users 路径
from processor.common.constants import (  # 枚举常量
    DOC_STATUS_CURRENT, DOC_STATUS_RETIRED, KNOWN_CATEGORIES, KNOWN_ROLES, ROLE_ALL,
)
from processor.common.error_codes import KBError, MANIFEST_INVALID  # 统一错误
from processor.common.schemas import DocMeta  # 文档登记结构

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")  # 生效日期格式 YYYY-MM-DD
REQUIRED_FIELDS = (  # 必填字段清单（缺任一即报错）
    "doc_id", "title", "version", "status", "effective_date", "equipment_model",
    "department", "contact", "category", "allowed_roles", "allowed_departments", "file_path",
)


def _known_roles_departments(users_path: Optional[str] = None) -> tuple[set[str], set[str]]:  # 从 users.yaml 收集角色与部门
    path = Path(users_path or app_config.users_path)  # 用户表路径
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {} if path.exists() else {}  # 容错读取
    roles: set[str] = set(KNOWN_ROLES)  # 已知角色（含内置 ALL）
    departments: set[str] = set()  # 已知部门
    for item in data.get("users", []) if isinstance(data, dict) else []:  # 遍历用户
        roles.update(str(r) for r in (item.get("roles") or []))  # 合并角色
        if item.get("department"):  # 有部门
            departments.add(str(item["department"]))  # 合并部门
    return roles, departments  # 返回集合


def _validate_one(raw: dict[str, Any], roles: set[str], departments: set[str]) -> list[str]:  # 校验单条文档登记，返回问题列表
    problems: list[str] = []  # 收集该条的问题
    doc_id = str(raw.get("doc_id", "<missing>"))  # 便于在错误信息中定位
    for field in REQUIRED_FIELDS:  # 必填检查
        if field not in raw or raw.get(field) is None:  # 缺失或 null
            problems.append(f"{doc_id}: 缺少必填字段 {field}")  # 记录问题
    if raw.get("status") not in (DOC_STATUS_CURRENT, DOC_STATUS_RETIRED):  # 状态取值检查
        problems.append(f"{doc_id}: status 必须为 现行/作废，实际 {raw.get('status')}")  # 记录问题
    if not DATE_RE.match(str(raw.get("effective_date", ""))):  # 日期格式检查
        problems.append(f"{doc_id}: effective_date 必须为 YYYY-MM-DD")  # 记录问题
    if raw.get("category") not in KNOWN_CATEGORIES:  # 类别检查
        problems.append(f"{doc_id}: category 必须为 sop/fault/regulation 之一")  # 记录问题
    for list_field in ("equipment_model", "allowed_roles", "allowed_departments"):  # 数组字段类型检查
        if not isinstance(raw.get(list_field), list):  # 不是列表
            problems.append(f"{doc_id}: {list_field} 必须为数组")  # 记录问题
    acl_roles = raw.get("allowed_roles") or []  # 取出允许角色
    if not acl_roles:  # ACL 必填（至少一个角色或 ALL）
        problems.append(f"{doc_id}: allowed_roles 不能为空（全员可读填 [ALL]）")  # 记录问题
    for role in acl_roles:  # 每个角色都要在 users.yaml 中存在（或为 ALL）
        if str(role) not in roles:  # 未知角色
            problems.append(f"{doc_id}: allowed_roles 中的角色 {role} 不在 users.yaml 中")  # 记录问题
    for dept in (raw.get("allowed_departments") or []):  # 部门同样校验
        if str(dept) not in departments:  # 未知部门
            problems.append(f"{doc_id}: allowed_departments 中的部门 {dept} 不在 users.yaml 中")  # 记录问题
    if raw.get("doc_id") and len(str(raw.get("doc_id"))) > 64:  # doc_id 长度限制（schema VARCHAR(64)）
        problems.append(f"{doc_id}: doc_id 超过 64 字符")  # 记录问题
    version_text = str(raw.get("version") or "").strip()  # 版本号（去空白；None/空串统一为空）
    if not version_text or len(version_text) > 32:  # 版本号强制非空且不超过 32 字符（PRD v0.17）
        problems.append(f"{doc_id}: version 不能为空且不超过 32 字符")  # 记录问题
    return problems  # 返回问题列表


def validate_manifest(  # 校验整个 manifest，通过则返回 DocMeta 列表
    manifest_path: Optional[str] = None,  # manifest 路径（默认 app_config.manifest_path）
    users_path: Optional[str] = None,  # users.yaml 路径（默认 app_config.users_path）
) -> list[DocMeta]:  # 返回全部登记条目（含作废）
    mpath = Path(manifest_path or app_config.manifest_path)  # manifest 文件路径
    if not mpath.exists():  # 文件不存在
        raise KBError(MANIFEST_INVALID, f"manifest 文件不存在：{mpath}", detail={"errors": [str(mpath)]})  # E17
    data = yaml.safe_load(mpath.read_text(encoding="utf-8")) or {}  # 解析 YAML
    raw_docs = data.get("docs", []) if isinstance(data, dict) else []  # 取 docs 列表
    roles, departments = _known_roles_departments(users_path)  # 已知角色与部门
    problems: list[str] = []  # 汇总全部问题
    if not isinstance(raw_docs, list) or not raw_docs:  # 空清单
        problems.append("manifest 中没有任何文档登记（docs 为空）")  # 记录问题
    metas: list[DocMeta] = []  # 通过校验后构造的 DocMeta 列表
    for raw in raw_docs:  # 逐条校验
        if not isinstance(raw, dict):  # 非字典条目
            problems.append("存在不是映射结构的文档条目")  # 记录问题
            continue  # 跳过该条
        problems.extend(_validate_one(raw, roles, departments))  # 单条规则校验
        version_text = str(raw.get("version") or "").strip()  # 版本号（去空白；构造 DocMeta 与校验共用）
        try:  # 尝试构造 DocMeta（规范化可选字段）
            metas.append(DocMeta(  # 构造
                doc_id=str(raw.get("doc_id", "")),  # 文档 ID
                title=str(raw.get("title", "")),  # 标题
                version=version_text,  # 版本（已去空白）
                status=str(raw.get("status", "")),  # 状态
                effective_date=str(raw.get("effective_date", "")),  # 生效日期
                supersedes=(str(raw["supersedes"]) if raw.get("supersedes") not in (None, "") else None),  # 替代版本号
                equipment_model=[str(x) for x in (raw.get("equipment_model") or [])],  # 型号数组
                department=str(raw.get("department", "")),  # 责任部门
                contact=str(raw.get("contact", "")),  # 联系人标识
                category=str(raw.get("category", "")),  # 类别
                allowed_roles=[str(x) for x in (raw.get("allowed_roles") or [])],  # 角色 ACL
                allowed_departments=[str(x) for x in (raw.get("allowed_departments") or [])],  # 部门 ACL
                file_path=str(raw.get("file_path", "")),  # 文件路径
                source=str(raw.get("source", "")),  # 来源
                version_label=str(raw.get("version_label") or ""),  # 原文件版本写法（可选）
                version_source=str(raw.get("version_source") or ""),  # 版本来源（可选）
            ))
        except Exception as exc:  # 构造失败
            problems.append(f"{raw.get('doc_id', '<missing>')}: 字段无法解析：{exc}")  # 记录问题

    # ===== 跨条目规则：版本唯一、每 doc_id 至多一个现行版、supersedes 有效 =====
    by_doc: dict[str, list[DocMeta]] = {}  # doc_id → 各版本
    for m in metas:  # 分组
        by_doc.setdefault(m.doc_id, []).append(m)  # 归组
    for doc_id, items in by_doc.items():  # 逐 doc_id 校验
        versions = [m.version for m in items]  # 版本列表
        if len(set(versions)) != len(versions):  # 版本号重复
            problems.append(f"{doc_id}: version 在同一 doc_id 内重复")  # 记录问题
        current = [m for m in items if m.status == DOC_STATUS_CURRENT]  # 现行版本
        if len(current) > 1:  # 多于一个现行版
            problems.append(f"{doc_id}: 同一 doc_id 存在多个现行版本（{ [m.version for m in current] }）")  # 记录问题
        for m in items:  # supersedes 校验
            if m.supersedes and m.supersedes not in versions:  # 指向不存在的版本
                problems.append(f"{doc_id}: {m.version} 的 supersedes={m.supersedes} 不存在于同一 doc_id")  # 记录问题
            if m.supersedes == m.version:  # 自己替代自己
                problems.append(f"{doc_id}: {m.version} 的 supersedes 不能指向自身")  # 记录问题
    if problems:  # 有任何问题 → 整批拒绝
        raise KBError(  # 抛出统一错误（E17）
            MANIFEST_INVALID,  # 错误码
            "manifest 校验失败：" + "；".join(problems[:10]),  # 中文摘要（最多列 10 条）
            detail={"errors": problems},  # 完整问题清单
        )
    return metas  # 返回全部登记条目


def load_doc_metas(manifest_path: Optional[str] = None) -> list[DocMeta]:  # 校验并返回全部条目（alias）
    return validate_manifest(manifest_path)  # 复用校验


def current_docs(manifest_path: Optional[str] = None) -> list[DocMeta]:  # 返回所有“现行”版本条目（入库/查询使用）
    return [m for m in validate_manifest(manifest_path) if m.status == DOC_STATUS_CURRENT]  # 过滤现行


def docs_index(manifest_path: Optional[str] = None) -> dict[str, DocMeta]:  # 返回 doc_id → 现行版 DocMeta（兜底/引用用）
    return {m.doc_id: m for m in current_docs(manifest_path)}  # 以 doc_id 为键


def known_models(manifest_path: Optional[str] = None) -> set[str]:  # 返回归一化后的已知设备型号集合
    models: set[str] = set()  # 结果集合
    for m in current_docs(manifest_path):  # 仅现行版
        for name in m.equipment_model:  # 每份文档的每个型号
            models.add(normalize_model(name))  # 归一化后加入
    return models  # 返回集合


def normalize_model(name: str) -> str:  # 型号归一化：小写 + 去空白 + 全角转半角
    text = str(name or "").strip().lower()  # 去首尾空白并转小写
    out = []  # 逐字符处理
    for ch in text:  # 遍历字符
        code = ord(ch)  # 取 Unicode 码点
        if code == 0x3000:  # 全角空格
            continue  # 去掉
        if 0xFF01 <= code <= 0xFF5E:  # 全角 ASCII 区
            ch = chr(code - 0xFEE0)  # 转半角
        if not ch.isspace():  # 去掉所有空白
            out.append(ch)  # 保留有效字符
    return "".join(out)  # 拼回字符串


__all__ = [  # 对外导出
    "validate_manifest", "load_doc_metas", "current_docs", "docs_index", "known_models", "normalize_model",
]
