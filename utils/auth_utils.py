"""鉴权工具（auth_utils）：PBKDF2 口令哈希、JWT 签发/校验、登录锁定、原 PDF ticket。

- 账号只存在 config/users.yaml（加盐哈希），不存明文；
- JWT 只携带 user_id，部门/角色每次请求从 users.yaml 实时读取；
- 文件 ticket 为 HMAC-SHA256 短期签名（绑定 user_id + doc_id + 过期时间）。
"""
from __future__ import annotations  # 延迟类型解析

import base64  # ticket 载荷编码
import hashlib  # PBKDF2 哈希
import hmac  # 常量时间比较、ticket 签名
import json  # ticket 载荷序列化
import secrets  # 生成随机盐
import time  # 时间戳与过期判断
from typing import Optional  # 类型注解

import jwt  # PyJWT：HS256 JWT
import yaml  # 读取 users.yaml

from config.auth_config import auth_config  # 鉴权配置
from processor.common.schemas import UserContext  # 用户上下文数据结构

# ==================== 口令哈希（标准库 PBKDF2-HMAC-SHA256） ====================
def hash_password(password: str, iterations: Optional[int] = None) -> str:  # 生成加盐口令哈希串
    iters = iterations or auth_config.pbkdf2_iterations  # 迭代次数（默认取配置）
    salt = secrets.token_bytes(16)  # 16 字节随机盐
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iters)  # 标准库 PBKDF2
    return f"pbkdf2_sha256${iters}${salt.hex()}${digest.hex()}"  # 存储格式：算法$迭代$盐$哈希


def verify_password(password: str, stored: str) -> bool:  # 校验明文口令与存储哈希是否匹配
    try:  # 解析存储串
        algo, iters_s, salt_hex, hash_hex = stored.split("$")  # 拆成四段
        if algo != "pbkdf2_sha256":  # 算法不支持时
            return False  # 校验失败
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iters_s))  # 用相同参数重算
        return hmac.compare_digest(digest.hex(), hash_hex)  # 常量时间比较，避免时序泄露
    except Exception:  # 格式非法等异常
        return False  # 一律视为不匹配


# ==================== 用户表（每次实时读取，角色变更下一轮生效） ====================
def load_users(users_path: Optional[str] = None) -> dict[str, dict]:  # 读取 users.yaml，返回 user_id → 用户字典
    path = users_path or auth_config.users_path  # 用户表路径（可覆盖）
    with open(path, "r", encoding="utf-8") as fh:  # 打开 YAML 文件
        data = yaml.safe_load(fh) or {}  # 解析 YAML（空文件按空字典处理）
    users = data.get("users", []) if isinstance(data, dict) else []  # 支持 {"users": [...]} 结构
    result: dict[str, dict] = {}  # 建立索引
    for item in users:  # 逐条登记
        if isinstance(item, dict) and item.get("user_id"):  # 必须有 user_id
            result[str(item["user_id"])] = item  # 以 user_id 为键保存
    return result  # 返回用户映射


def get_user_context(user_id: str) -> Optional[UserContext]:  # 按 user_id 构造 UserContext（实时读取）
    record = load_users().get(user_id)  # 从用户表现查
    if not record:  # 用户不存在
        return None  # 返回 None
    return UserContext(  # 构造上下文对象
        user_id=str(record["user_id"]),  # 用户 ID
        name=str(record.get("name", user_id)),  # 姓名
        department=str(record.get("department", "")),  # 部门
        roles=[str(r) for r in (record.get("roles") or [])],  # 角色列表
    )


def authenticate(username: str, password: str) -> Optional[UserContext]:  # 校验用户名/口令，成功返回用户上下文
    record = load_users().get(username)  # 按 user_id/用户名查用户
    if not record:  # 用户不存在：仍做一次哈希防止时序差异（可省略）
        return None  # 返回 None
    if not verify_password(password, str(record.get("password_hash", ""))):  # 口令不匹配
        return None  # 返回 None
    return get_user_context(username)  # 成功后返回实时用户上下文


def known_role_departments() -> tuple[set[str], set[str]]:  # 收集 users.yaml 中出现的所有角色与部门（manifest 校验用）
    roles: set[str] = set()  # 角色集合
    departments: set[str] = set()  # 部门集合
    for record in load_users().values():  # 遍历所有用户
        roles.update(str(r) for r in (record.get("roles") or []))  # 合并角色
        if record.get("department"):  # 有部门时
            departments.add(str(record["department"]))  # 合并部门
    return roles, departments  # 返回两个集合


# ==================== 登录失败锁定（进程内计数） ====================
_login_failures: dict[str, dict] = {}  # username → {"count": 连续失败次数, "locked_until": 解锁时间戳}


def is_locked(username: str) -> int:  # 返回剩余锁定秒数（0 表示未锁定）
    state = _login_failures.get(username)  # 取状态
    if not state:  # 无记录
        return 0  # 未锁定
    remain = int(state.get("locked_until", 0) - time.time())  # 计算剩余秒数
    if remain > 0:  # 仍在锁定期
        return remain  # 返回剩余秒数
    if state.get("locked_until"):  # 锁定已到期
        _login_failures.pop(username, None)  # 清理过期状态（重新计数）
    return 0  # 未锁定


def register_login_failure(username: str) -> int:  # 记录一次失败；若触发锁定返回锁定秒数
    state = _login_failures.setdefault(username, {"count": 0, "locked_until": 0})  # 取或建状态
    state["count"] = int(state.get("count", 0)) + 1  # 失败次数 +1
    if state["count"] >= auth_config.login_max_fails:  # 达到上限
        state["locked_until"] = time.time() + auth_config.login_lock_seconds  # 写入解锁时间
        state["count"] = 0  # 计数清零（锁定到期后重新从 0 开始）
        return auth_config.login_lock_seconds  # 返回锁定秒数
    return 0  # 尚未锁定


def reset_login_failures(username: str) -> None:  # 登录成功后清零失败计数
    _login_failures.pop(username, None)  # 删除该账号的失败状态


# ==================== JWT（HS256，只携带 user_id） ====================
def create_token(user_id: str) -> tuple[str, int]:  # 签发 access token，返回 (token, 有效秒数)
    now = int(time.time())  # 当前时间戳
    ttl = auth_config.token_ttl_seconds  # 有效期（秒）
    payload = {"sub": user_id, "iat": now, "exp": now + ttl}  # 只包含 user_id 与时间戳（角色不写进 token）
    token = jwt.encode(payload, auth_config.secret, algorithm=auth_config.jwt_alg)  # HS256 签名
    return token, ttl  # 返回 token 与有效秒数


def decode_token(token: str) -> Optional[str]:  # 校验 token，成功返回 user_id，失败返回 None
    try:  # 捕获过期/签名错误等
        payload = jwt.decode(token, auth_config.secret, algorithms=[auth_config.jwt_alg])  # 验签并校验 exp
        return str(payload.get("sub")) if payload.get("sub") else None  # 返回 user_id
    except Exception:  # 任何校验失败
        return None  # 统一返回 None（由调用方转 401）


# ==================== 原 PDF 短期 ticket（HMAC 签名，绑定 user_id + doc_id） ====================
def _b64url(raw: bytes) -> str:  # URL 安全的 base64 编码（去填充）
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")  # 编码并去 "="


def _b64url_decode(text: str) -> bytes:  # URL 安全 base64 解码（自动补填充）
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))  # 补齐 "=" 后解码


def _ticket_sig(payload_b64: str) -> str:  # 计算 ticket 的 HMAC-SHA256 签名（十六进制）
    return hmac.new(auth_config.secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()  # HMAC 签名


def create_file_ticket(user_id: str, doc_id: str) -> tuple[str, int]:  # 生成短期文件 ticket，返回 (ticket, 有效秒数)
    ttl = auth_config.file_ticket_ttl  # 有效期（默认 300 秒）
    payload = {"u": user_id, "d": doc_id, "e": int(time.time()) + ttl}  # 载荷：用户、文档、过期时间
    payload_b64 = _b64url(json.dumps(payload, separators=(",", ":")).encode("utf-8"))  # 载荷编码
    return f"{payload_b64}.{_ticket_sig(payload_b64)}", ttl  # ticket = 载荷.签名


def verify_file_ticket(ticket: str) -> Optional[tuple[str, str]]:  # 校验 ticket，成功返回 (user_id, doc_id)
    try:  # 捕获格式/签名异常
        payload_b64, sig = ticket.split(".", 1)  # 拆分载荷与签名
        if not hmac.compare_digest(_ticket_sig(payload_b64), sig):  # 签名不一致
            return None  # 校验失败
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))  # 解码载荷
        if int(payload.get("e", 0)) < int(time.time()):  # 已过期
            return None  # 校验失败
        return str(payload.get("u")), str(payload.get("d"))  # 返回用户与文档
    except Exception:  # 任何异常都按无效处理
        return None  # 校验失败


__all__ = [  # 对外导出
    "hash_password", "verify_password", "load_users", "get_user_context", "authenticate",
    "known_role_departments", "is_locked", "register_login_failure", "reset_login_failures",
    "create_token", "decode_token", "create_file_ticket", "verify_file_ticket",
]
