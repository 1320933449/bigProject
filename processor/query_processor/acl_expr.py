"""权限 / 状态 / 型号过滤表达式构造（acl_expr.py，F11 权限重点 / SPEC §5.4.2、§11.8）。

语义（两种实现一致）：
  status = "active"（默认；历史版本查询时为 "archived"）
  AND ( acl_roles 含 "ALL" OR acl_roles 含 用户任一角色 OR acl_departments 含 用户部门 )
  AND ( 可选：equipment_model 含任一命中型号 )
语法由 store_kind 决定：milvus 用 == 与 ARRAY_CONTAINS(...)；tencent_vectordb 用 = 与 like 包含匹配
（VectorDB 的数组包含语法需在 T1.3 实测校对，如有差异只改本文件）。
另提供动作权限判断：查看历史版本 / 上传 / 审核（PRD v0.17，角色集合可由环境变量配置）。
"""
from __future__ import annotations  # 延迟类型解析

from config.auth_config import auth_config  # 动作权限角色配置（UPLOAD_ROLES/REVIEW_ROLES/HISTORY_VIEW_ROLES）
from config.vector_store_config import vector_store_config  # 向量库配置（默认实现类型）
from processor.common.constants import (  # 常量
    CHUNK_STATUS_ACTIVE, CHUNK_STATUS_ARCHIVED, ROLE_ALL, STORE_MILVUS, STORE_TENCENT_VECTORDB,
)
from processor.common.schemas import UserContext  # 用户上下文


def _esc(value: str) -> str:  # 过滤表达式字符串转义
    return str(value).replace("\\", "\\\\").replace('"', '\\"')  # 转义反斜杠与双引号


def _role_set(user: UserContext) -> set[str]:  # 当前用户角色集合（大写规范化）
    return {str(r).strip().upper() for r in (user.roles or []) if str(r).strip()}  # 去空白并转大写


def can_view_history(user: UserContext) -> bool:  # 是否有权查看历史版本（archived）
    allowed = {str(r).upper() for r in auth_config.history_view_roles}  # 配置的可查历史角色
    return bool(_role_set(user) & allowed)  # 任一角色命中即可


def can_upload(user: UserContext) -> bool:  # 是否有上传角色资格（是否本部门另由上传服务校验）
    allowed = {str(r).upper() for r in auth_config.upload_roles}  # 配置的可上传角色
    return bool(_role_set(user) & allowed)  # 任一角色命中即可


def can_review(user: UserContext, doc_department: str) -> bool:  # 是否能审核某部门文档（角色 + 同部门）
    allowed = {str(r).upper() for r in auth_config.review_roles}  # 配置的审核角色
    if not (_role_set(user) & allowed):  # 角色不满足
        return False  # 不可审核
    return bool(doc_department) and user.department == doc_department  # 必须同部门


def build_filter_expr(  # 构造过滤表达式字符串
    user: UserContext,  # 当前用户（角色 + 部门）
    models: list[str] | None = None,  # 可选设备型号过滤
    store_kind: str | None = None,  # 向量库实现类型
    status: str | None = None,  # chunk 状态过滤（默认 active；历史查询传 archived）
) -> str:  # 返回过滤表达式
    kind = (store_kind or vector_store_config.store or "milvus").strip().lower()  # 实现类型（默认取配置，兜底 Milvus）
    if kind not in (STORE_MILVUS, STORE_TENCENT_VECTORDB):  # 未知识别
        from processor.common.error_codes import KBError, RETRIEVAL_UNAVAILABLE  # 延迟导入
        raise KBError(RETRIEVAL_UNAVAILABLE, f"未知的向量库类型：{kind}")  # 明确报错
    status_val = (status or CHUNK_STATUS_ACTIVE).strip().lower()  # 默认只查现行版 active
    if status_val not in (CHUNK_STATUS_ACTIVE, CHUNK_STATUS_ARCHIVED):  # 仅允许 active / archived
        from processor.common.error_codes import KBError, RETRIEVAL_UNAVAILABLE  # 延迟导入
        raise KBError(RETRIEVAL_UNAVAILABLE, f"未知的检索状态：{status_val}")  # 明确报错
    roles = [ROLE_ALL] + [str(r) for r in (user.roles or [])]  # 公共角色 ALL + 用户全部角色
    if user.department:  # 用户有部门时加入部门条件
        depts = [user.department]  # 只匹配用户自己的部门
    else:  # 无部门
        depts = []  # 不生成部门条件
    model_list = [str(m) for m in (models or []) if str(m).strip()]  # 规范化型号列表（去空）
    if kind == STORE_MILVUS:  # ===== Milvus 语法 =====
        role_terms = [f'ARRAY_CONTAINS(acl_roles, "{_esc(r)}")' for r in roles]  # 角色包含匹配
        dept_terms = [f'ARRAY_CONTAINS(acl_departments, "{_esc(d)}")' for d in depts]  # 部门包含匹配
        acl_expr = "(" + " or ".join(role_terms + dept_terms) + ")"  # 权限条件（角色 OR 部门）
        expr = f'status == "{status_val}" and {acl_expr}'  # 状态（active/archived）+ 权限
        if model_list:  # 可选型号过滤
            model_terms = [f'ARRAY_CONTAINS(equipment_model, "{_esc(m)}")' for m in model_list]  # 型号 OR 展开
            expr = f"{expr} and (" + " or ".join(model_terms) + ")"  # 追加型号条件
        return expr  # 返回 Milvus expr
    # ===== 腾讯云 VectorDB 语法（T1.3 需按官方过滤表达式校对 like/数组包含写法）=====
    role_terms = [f'acl_roles like "%\\"{_esc(r)}\\"%"' for r in roles]  # 数组包含：字符串化后模糊匹配（TODO T1.3 校对）
    dept_terms = [f'acl_departments like "%\\"{_esc(d)}\\"%"' for d in depts]  # 部门包含匹配
    acl_expr = "(" + " or ".join(role_terms + dept_terms) + ")"  # 权限条件
    expr = f'status = "{status_val}" and {acl_expr}'  # 状态 + 权限
    if model_list:  # 可选型号过滤
        model_terms = [f'equipment_model like "%\\"{_esc(m)}\\"%"' for m in model_list]  # 型号包含匹配
        expr = f"{expr} and (" + " or ".join(model_terms) + ")"  # 追加型号条件
    return expr  # 返回 VectorDB 过滤表达式


def can_access(meta_roles: list[str], meta_depts: list[str], user: UserContext) -> bool:  # 应用层等价判断（/files 鉴权、测试用）
    if ROLE_ALL in (meta_roles or []):  # 全员可读
        return True  # 允许
    if set(user.roles or []) & set(meta_roles or []):  # 任一角色命中
        return True  # 允许
    if user.department and user.department in (meta_depts or []):  # 部门命中
        return True  # 允许
    return False  # 均未命中 → 拒绝


__all__ = [  # 对外导出
    "build_filter_expr", "can_access", "can_view_history", "can_upload", "can_review",
]
