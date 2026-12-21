"""h_node：证据判定（h_node_evidence_gate.py，SPEC §5.2.4 / D5 / E9）。

纯规则，不调用 LLM：
- 重排后剩余候选数 ≥ 1 → decision="answer"（进入生成）；
- 剩余候选数 = 0（无候选或全部低于阈值）→ decision="fallback"、gate_reason="no_evidence"（进入兜底）。
"""
from __future__ import annotations  # 延迟类型解析

from typing import Any  # 类型注解

from processor.query_processor.base import NodeBase  # 节点基类


class NodeEvidenceGate(NodeBase):  # h_node 节点
    name = "h_node_evidence_gate"  # 节点名

    def process(self, state: dict[str, Any]) -> dict[str, Any]:  # 执行证据判定
        kept = state.get("reranked_docs") or []  # 重排后剩余候选（已做权限过滤）
        if len(kept) >= 1:  # 有候选 → 允许生成
            return {"decision": "answer", "gate_reason": "ok"}  # 进入生成节点
        return {"decision": "fallback", "gate_reason": "no_evidence"}  # 无候选 → 兜底（E9）


__all__ = ["NodeEvidenceGate"]  # 对外导出
