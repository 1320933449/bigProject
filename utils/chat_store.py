"""会话与多轮历史存储（chat_store，MongoDB）。

- sessions 集合：session_id（唯一）→ user_id（会话归属校验）；
- chat_messages 集合：按 (user_id, session_id) 隔离保存 user / assistant 消息与 citations；
- 所有方法在 Mongo 不可用时抛出异常，由调用方按 E12 降级为单轮问答。
"""
from __future__ import annotations  # 延迟类型解析

import uuid  # 生成 session_id（服务端生成并绑定用户）
from datetime import datetime, timezone  # 时间戳
from typing import Any, Optional  # 类型注解

from pymongo import ASCENDING, DESCENDING, MongoClient  # MongoDB 驱动

from processor.common.constants import MSG_ROLE_ASSISTANT, MSG_ROLE_USER  # 消息角色常量
from processor.common.schemas import Turn  # 历史消息结构


class ChatStore:  # 会话与历史存储封装
    def __init__(self, mongo_url: str, db_name: str, timeout_ms: int = 2000) -> None:  # 构造：记录连接信息
        self._client = MongoClient(mongo_url, serverSelectionTimeoutMS=timeout_ms)  # 短超时连接（避免卡死请求）
        self._db = self._client[db_name]  # 目标数据库
        self._sessions = self._db["sessions"]  # 会话集合
        self._messages = self._db["chat_messages"]  # 历史消息集合
        self._indexed = False  # 是否已建索引标记

    def _ensure_indexes(self) -> None:  # 懒建索引（幂等）
        if self._indexed:  # 已建过
            return  # 跳过
        self._sessions.create_index([("session_id", ASCENDING)], unique=True)  # 会话 ID 唯一索引
        self._messages.create_index([("user_id", ASCENDING), ("session_id", ASCENDING), ("ts", DESCENDING)])  # 历史查询索引
        self._indexed = True  # 标记完成

    def ping(self) -> bool:  # 连通性检查（doctor 用）
        try:  # 捕获连接异常
            self._client.admin.command("ping")  # 发送 ping 命令
            return True  # 成功
        except Exception:  # 失败
            return False  # down

    # ---------- 会话 ----------
    def create_session(self, user_id: str) -> str:  # 为当前用户创建会话，返回新 session_id
        self._ensure_indexes()  # 确保索引存在
        session_id = uuid.uuid4().hex  # 服务端生成随机 session_id
        self._sessions.insert_one(  # 写入会话记录（绑定用户）
            {"session_id": session_id, "user_id": user_id, "created_at": datetime.now(timezone.utc)}  # 字段
        )
        return session_id  # 返回会话 ID

    def get_session_owner(self, session_id: str) -> Optional[str]:  # 查询会话归属的 user_id
        self._ensure_indexes()  # 确保索引存在
        doc = self._sessions.find_one({"session_id": session_id}, {"user_id": 1})  # 只取 user_id 字段
        return str(doc["user_id"]) if doc and doc.get("user_id") else None  # 返回归属用户或 None

    # ---------- 历史消息 ----------
    def save_message(  # 保存一条消息（用户问题或助手最终答复）
        self,
        user_id: str,  # 用户 ID（隔离维度）
        session_id: str,  # 会话 ID
        role: str,  # user / assistant
        text: str,  # 消息文本
        *,
        citations: Optional[list[dict[str, Any]]] = None,  # 助手回答的引用列表（可选）
        rewritten_query: Optional[str] = None,  # 查询改写结果（可选）
    ) -> None:  # 无返回值
        self._ensure_indexes()  # 确保索引存在
        self._messages.insert_one(  # 插入消息文档
            {  # 文档字段
                "user_id": user_id,  # 用户 ID
                "session_id": session_id,  # 会话 ID
                "role": role,  # 角色
                "text": text,  # 文本
                "citations": citations or [],  # 引用列表
                "rewritten_query": rewritten_query or "",  # 改写后查询
                "ts": datetime.now(timezone.utc),  # 时间戳（用于排序）
            }
        )

    def get_recent_messages(self, user_id: str, session_id: str, limit: int = 10) -> list[Turn]:  # 读取最近 N 条历史（按时间正序返回）
        self._ensure_indexes()  # 确保索引存在
        cursor = self._messages.find(  # 查询当前用户当前会话的消息
            {"user_id": user_id, "session_id": session_id},  # 双维度隔离
            {"role": 1, "text": 1, "ts": 1},  # 只取必要字段
        ).sort("ts", DESCENDING).limit(limit)  # 取最近 limit 条
        items = list(cursor)  # 转为列表
        items.reverse()  # 反转为时间正序（旧→新，便于 LLM 理解）
        return [Turn(role=str(it.get("role", "")), text=str(it.get("text", ""))) for it in items]  # 转成 Turn 列表

    def save_user_message(self, user_id: str, session_id: str, text: str) -> None:  # 便捷方法：保存用户问题
        self.save_message(user_id, session_id, MSG_ROLE_USER, text)  # 调用通用保存

    def save_assistant_message(self, user_id: str, session_id: str, text: str, citations: list[dict] | None = None, rewritten_query: str | None = None) -> None:  # 便捷方法：保存助手回答
        self.save_message(user_id, session_id, MSG_ROLE_ASSISTANT, text, citations=citations, rewritten_query=rewritten_query)  # 调用通用保存


_store: ChatStore | None = None  # 进程级单例


def get_chat_store() -> ChatStore:  # 获取默认 ChatStore 单例（按环境变量 MONGO_URL / MONGO_DB_NAME）
    global _store  # 允许修改单例
    if _store is None:  # 尚未创建
        import os  # 延迟读取环境变量
        _store = ChatStore(os.getenv("MONGO_URL", "mongodb://localhost:27017"), os.getenv("MONGO_DB_NAME", "kb001"))  # 构造
    return _store  # 返回单例


def set_chat_store(store: ChatStore | None) -> None:  # 注入/重置单例（测试用）
    global _store  # 允许修改单例
    _store = store  # None 表示下次重建


__all__ = ["ChatStore", "get_chat_store", "set_chat_store"]  # 对外导出
