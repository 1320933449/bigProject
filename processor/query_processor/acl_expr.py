"""权限 / 状态 / 型号过滤表达式构造（acl_expr.py，F11 权限重点 / SPEC §5.4.2、§11.8）。

语义（两种实现一致）：
  status = "active"
  AND ( acl_roles 含 "ALL" OR acl_roles 含 用户任一角色 OR acl_departments 含 用户部门 )
  AND ( 可选：equipment_model 含任一命中型号 )
语法由 store_kind 决定：milvus 用 == 与 ARRAY_CONTAINS(...)；tencent_vectordb 用 = 与 like 包含匹配
（VectorDB 的数组包含语法需在 T1.3 实测校对，如有差异只改本文件）。
"""
from __future__ import annotations  # 延迟类型解析

from config.vector_store_config import vector_store_config  # 向量库配置（默认实现类型）
from processor.common.constants import CHUNK_STATUS_ACTIVE, ROLE_ALL, STORE_MILVUS, STORE_TENCENT_VECTORDB  # 常量
from processor.common.schemas import UserContext  # 用户上下文


def _esc(value: str) -> str:  # 过滤表达式字符串转义
    return str(value).replace("\\", "\\\\").replace('"', '\\"')  # 转义反斜杠与双引号


def build_filter_expr(user: UserContext, models: list[str] | None = None, store_kind: str | None = None) -> str:  # 构造过滤表达式字符串
    kind = (store_kind or vector_store_config.store or "tencent_vectordb").strip().lower()  # 实现类型（默认取配置，兜底 VectorDB）
    if kind not in (STORE_MILVUS, STORE_TENCENT_VECTORDB):  # 未知识别
        from processor.common.error_codes import KBError, RETRIEVAL_UNAVAILABLE  # 延迟导入
        raise KBError(RETRIEVAL_UNAVAILABLE, f"未知的向量库类型：{kind}")  # 明确报错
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
        expr = f'status == "{CHUNK_STATUS_ACTIVE}" and {acl_expr}'  # 现行版 + 权限
        if model_list:  # 可选型号过滤
            model_terms = [f'ARRAY_CONTAINS(equipment_model, "{_esc(m)}")' for m in model_list]  # 型号 OR 展开
            expr = f"{expr} and (" + " or ".join(model_terms) + ")"  # 追加型号条件
        return expr  # 返回 Milvus expr
    # ===== 腾讯云 VectorDB 语法（T1.3 需按官方过滤表达式校对 like/数组包含写法）=====
    role_terms = [f'acl_roles like "%\\"{_esc(r)}\\"%"' for r in roles]  # 数组包含：字符串化后模糊匹配（TODO T1.3 校对）
    dept_terms = [f'acl_departments like "%\\"{_esc(d)}\\"%"' for d in depts]  # 部门包含匹配
    acl_expr = "(" + " or ".join(role_terms + dept_terms) + ")"  # 权限条件
    expr = f'status = "{CHUNK_STATUS_ACTIVE}" and {acl_expr}'  # 现行版 + 权限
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


__all__ = ["build_filter_expr", "can_access"]  # 对外导出
