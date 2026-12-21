"""Web 鉴权依赖（web/api/auth.py，F11 / SPEC §3 D2 / §11.8）。

- get_current_user：从 Authorization: Bearer <JWT> 解析 user_id，并实时读取 users.yaml 的部门/角色；
- require_session_owner：校验 session 归属当前用户（防止冒用他人 session 读取 SSE / 历史）；
- bearer_from_header：从请求头取出 token 字符串（不抛异常，供 /files ticket 场景复用）。
"""
from __future__ import annotations  # 延迟类型解析

from typing import Optional  # 类型注解

from fastapi import Header, HTTPException  # FastAPI 依赖与异常

from processor.common.error_codes import AUTH_FORBIDDEN, AUTH_INVALID, AUTH_REQUIRED  # 错误码
from processor.common.schemas import UserContext  # 用户上下文
from utils.auth_utils import decode_token, get_user_context  # JWT 解析 + users.yaml 实时读取
from utils.chat_store import get_chat_store  # 会话归属查询


def http_error(status_code: int, code: str, message: str) -> HTTPException:  # 统一构造 HTTP 错误（detail 含错误码）
    return HTTPException(status_code=status_code, detail={"code": code, "message": message})  # FastAPI 异常


def bearer_from_header(authorization: Optional[str]) -> Optional[str]:  # 从 Authorization 头提取 Bearer token
    if not authorization:  # 没有头
        return None  # 返回 None
    parts = authorization.split(" ", 1)  # 拆成 ["Bearer", "<token>"]
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():  # 格式非法
        return None  # 返回 None
    return parts[1].strip()  # 返回 token


def user_from_token(token: str) -> UserContext:  # token → 实时用户上下文（失败抛 401）
    user_id = decode_token(token)  # 验签并校验过期
    if not user_id:  # 无效/过期
        raise http_error(401, AUTH_INVALID, "登录已失效，请重新登录")  # 401 AUTH_INVALID（E1）
    user = get_user_context(user_id)  # 实时读取用户（角色/部门变更下一轮生效）
    if user is None:  # 用户已被删除
        raise http_error(401, AUTH_INVALID, "登录已失效，请重新登录")  # 401
    return user  # 返回用户上下文


def get_current_user(authorization: Optional[str] = Header(default=None)) -> UserContext:  # FastAPI 依赖：强制登录
    token = bearer_from_header(authorization)  # 提取 token
    if not token:  # 未携带/格式错误
        raise http_error(401, AUTH_REQUIRED, "未登录或缺少 Bearer token")  # 401 AUTH_REQUIRED（E1）
    return user_from_token(token)  # 解析并返回用户


def require_session_owner(session_id: str, user: UserContext) -> None:  # 校验 session 归属当前用户（不满足抛 403）
    try:  # 查询会话归属
        owner = get_chat_store().get_session_owner(session_id)  # session_id → user_id
    except Exception as exc:  # Mongo 不可用
        raise http_error(503, "RETRIEVAL_UNAVAILABLE", f"会话服务暂不可用：{exc}") from exc  # 503
    if not owner or owner != user.user_id:  # 不存在或属于别人（统一按越权处理，不泄露是否存在）
        raise http_error(403, AUTH_FORBIDDEN, "无权访问该会话")  # 403 AUTH_FORBIDDEN（E19）


__all__ = ["http_error", "bearer_from_header", "user_from_token", "get_current_user", "require_session_owner"]  # 对外导出
