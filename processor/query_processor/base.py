"""查询流程节点基类（query_processor/base.py）。

- 节点只需实现 process(state) 并返回“局部更新字典”；
- __call__ 自动记录本节点耗时（毫秒）并合并进 state.timings；
- emit_event 统一流式事件出口：优先用 state["emit"] 回调（CLI/测试），否则推送到 SSE 会话队列。
"""
from __future__ import annotations  # 延迟类型解析

import time  # 计时
from abc import ABC, abstractmethod  # 抽象基类工具
from typing import Any  # 类型注解

from processor.common.constants import SSE_DELTA, SSE_ERROR, SSE_FINAL  # SSE 事件名
from tool.logger import logger  # 日志器（沿用骨架）


class NodeBase(ABC):  # 查询节点基类
    name: str = "base_node"  # 节点名（子类覆盖，写入 timings）

    def __call__(self, state: dict[str, Any]) -> dict[str, Any]:  # 调用节点：执行 + 计时
        start = time.time()  # 开始时间
        logger.info(f"--- {self.name} 开始 ---")  # 开始日志
        result = self.process(dict(state)) or {}  # 复制状态执行，拿到局部更新字典
        timings = dict(state.get("timings") or {})  # 复制已有耗时
        timings[self.name] = round((time.time() - start) * 1000, 1)  # 记录本节点毫秒耗时
        result["timings"] = timings  # 写回耗时
        logger.info(f"--- {self.name} 完成（{timings[self.name]}ms） ---")  # 完成日志
        return result  # 返回局部更新

    @abstractmethod
    def process(self, state: dict[str, Any]) -> dict[str, Any]:  # 子类实现节点逻辑
        raise NotImplementedError  # 必须由子类覆盖


def emit_event(state: dict[str, Any], event: str, data: dict[str, Any]) -> None:  # 发出一个流式事件（统一的出口）
    emit = state.get("emit")  # 取回调（CLI / 测试注入）
    if callable(emit):  # 有回调直接用
        emit(event, data)  # 调用回调
        return  # 结束
    try:  # 否则推送到 SSE 会话队列（Web 模式）
        from utils.sse_utils import push_to_session  # 沿用骨架 SSE 工具（延迟导入）
        push_to_session(state.get("session_id", ""), event, data)  # 推入该会话队列
    except Exception:  # SSE 推送失败不影响主流程
        pass  # 忽略


def emit_delta(state: dict[str, Any], delta: str) -> None:  # 发送一段增量文本
    emit_event(state, SSE_DELTA, {"run_id": state.get("run_id", ""), "delta": delta})  # 负载：run_id + delta


def emit_final(state: dict[str, Any], payload: dict[str, Any]) -> None:  # 发送 FINAL（权威输出）
    emit_event(state, SSE_FINAL, payload)  # 负载由服务层组装（含 status/answer/citations/timings）


def emit_error(state: dict[str, Any], code: str, message: str, partial: str = "") -> None:  # 发送 ERROR
    emit_event(state, SSE_ERROR, {"run_id": state.get("run_id", ""), "code": code, "message": message, "partial_answer": partial})  # 负载


__all__ = ["NodeBase", "emit_event", "emit_delta", "emit_final", "emit_error"]  # 对外导出
