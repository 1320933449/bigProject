"""鉴权相关配置（auth_config）。

包括 JWT 密钥与有效期、登录失败锁定参数、原 PDF 短期 ticket 有效期、用户表路径与口令哈希参数。
"""
import os  # 读取环境变量
from dataclasses import dataclass  # 数据类

from dotenv import load_dotenv  # 加载 .env

load_dotenv(override=True)  # 启动时加载 .env；override=True 使 .env 优先于系统已有环境变量


def _parse_ttl_seconds(raw: str, default_seconds: int) -> int:  # 解析 “8h / 30m / 300s / 300” 形式的有效期
    text = (raw or "").strip().lower()  # 去空白并转小写
    if not text:  # 未配置时
        return default_seconds  # 返回默认秒数
    try:  # 支持带单位后缀的写法
        if text.endswith("h"):  # 小时
            return int(float(text[:-1]) * 3600)  # 换算成秒
        if text.endswith("m"):  # 分钟
            return int(float(text[:-1]) * 60)  # 换算成秒
        if text.endswith("s"):  # 秒
            return int(float(text[:-1]))  # 直接取整
        return int(text)  # 纯数字按秒处理
    except ValueError:  # 无法解析时
        return default_seconds  # 回退默认值


@dataclass
class AuthConfig:  # 鉴权配置容器
    secret: str  # HS256 JWT 与文件 ticket 的签名密钥（AUTH_SECRET）
    token_ttl_seconds: int = 8 * 3600  # access token 有效期（秒），默认 8h
    login_max_fails: int = 5  # 同一账号连续失败多少次后锁定
    login_lock_seconds: int = 60  # 锁定时长（秒）
    file_ticket_ttl: int = 300  # 原 PDF 短期 ticket 有效期（秒）
    users_path: str = "config/users.yaml"  # 用户表文件路径
    pbkdf2_iterations: int = 120_000  # PBKDF2-HMAC-SHA256 迭代次数
    jwt_alg: str = "HS256"  # JWT 签名算法
    upload_roles: tuple[str, ...] = ("ENGINEER", "PROCESS", "FUNC", "HR", "DEPT_HEAD")  # 可上传角色
    review_roles: tuple[str, ...] = ("DEPT_HEAD",)  # 可审核角色（还需同部门）
    history_view_roles: tuple[str, ...] = ("ENGINEER", "PROCESS", "DEPT_HEAD", "HR", "MANAGER")  # 可查历史版本角色


def _parse_roles(raw: str | None, default: tuple[str, ...]) -> tuple[str, ...]:  # 解析逗号分隔的角色列表
    if not raw or not raw.strip():  # 未配置或空串
        return default  # 使用默认角色集合
    roles = tuple(r.strip().upper() for r in raw.split(",") if r.strip())  # 拆分并规范化
    return roles or default  # 全空时回退默认


def _load_auth_config() -> AuthConfig:  # 从环境变量组装 AuthConfig
    return AuthConfig(  # 各项均可由 .env 覆盖
        secret=os.getenv("AUTH_SECRET", "dev-only-change-me-secret-please-set-in-env"),  # 默认值仅供本地开发占位（>=32 字节）
        token_ttl_seconds=_parse_ttl_seconds(os.getenv("TOKEN_TTL", "8h"), 8 * 3600),  # token 有效期
        login_max_fails=int(os.getenv("LOGIN_MAX_FAILS", "5")),  # 连续失败上限
        login_lock_seconds=int(os.getenv("LOGIN_LOCK_SECONDS", "60")),  # 锁定时长
        file_ticket_ttl=int(os.getenv("FILE_TICKET_TTL", "300")),  # 文件 ticket 有效期
        users_path=os.getenv("USERS_PATH", "config/users.yaml"),  # 用户表路径
        upload_roles=_parse_roles(os.getenv("UPLOAD_ROLES"), ("ENGINEER", "PROCESS", "FUNC", "HR", "DEPT_HEAD")),  # 上传角色
        review_roles=_parse_roles(os.getenv("REVIEW_ROLES"), ("DEPT_HEAD",)),  # 审核角色
        history_view_roles=_parse_roles(os.getenv("HISTORY_VIEW_ROLES"), ("ENGINEER", "PROCESS", "DEPT_HEAD", "HR", "MANAGER")),  # 历史版本可查角色
    )


auth_config: AuthConfig = _load_auth_config()  # 全局单例

__all__ = ["AuthConfig", "auth_config", "_parse_ttl_seconds"]  # 对外导出
