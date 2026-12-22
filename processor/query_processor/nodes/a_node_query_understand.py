"""a_node：查询理解（多轮改写 + 可选设备型号识别，替代骨架 a_node_item_name_confirm）。

- 保留骨架“读历史 + LLM 重写问题”的思路，删除“无商品名即短路拒答”逻辑；
- 型号明确但库里没有 → model_status="absent"（图路由直接到兜底节点，E5）。
"""
from __future__ import annotations  # 延迟类型解析

from typing import Any

from processor.common.constants import SSE_DELTA  # SSE 事件名（常量保留）
from processor.common.schemas import UserContext  # 类型（仅注释）
from processor.query_processor.acl_expr import can_view_history  # 历史版本查看权限判断
from processor.query_processor.base import NodeBase  # 节点基类
from processor.query_processor.query_understand import understand_query  # 查询理解逻辑


class NodeQueryUnderstand(NodeBase):  # a_node 实现
    name = "a_node_query_understand"  # 节点名

    def process(self, state: dict[str, Any]) -> dict[str, Any]:  # 执行查询理解
        question = str(state.get("question") or "").strip()  # 用户原问题
        history = state.get("history") or []  # 历史消息（Turn 列表，可为空）
        qu = understand_query(question, history=history)  # 调用查询理解（内部处理 E4 降级 / E5 absent 标记）
        user = state.get("user")  # 当前用户（UserContext）
        update: dict[str, Any] = {  # 组装局部更新
            "qu": qu,  # 查询理解结果
            "rewritten_query": qu.rewritten_query,  # 改写后查询（下游检索 / 生成使用）
            "retrieval_status": "active",  # 默认只查现行版
        }
        if qu.model_status == "absent":  # 明确提到型号但库中无该型号现行文档
            update["decision"] = "fallback"  # 判定为兜底
            update["gate_reason"] = "model_no_docs"  # E5 原因
            return update  # 返回局部更新
        if qu.history_intent:  # 识别到历史版本意图（自动识别，PRD v0.17 §5.2.8）
            if user is not None and can_view_history(user):  # 有历史查看权限（ENGINEER/PROCESS/DEPT_HEAD/HR/MANAGER）
                update["retrieval_status"] = "archived"  # 改查归档版本（仍受文档 ACL 约束）
            else:  # 无权限（OPERATOR/FUNC）→ E21 兜底，不检索归档版本
                update["decision"] = "fallback"  # 判定为兜底
                update["gate_reason"] = "history_forbidden"  # 无权查看历史版本
        return update  # 返回局部更新


__all__ = ["NodeQueryUnderstand"]  # 对外导出
