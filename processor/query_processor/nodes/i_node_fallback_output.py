"""i_node：无依据兜底输出（i_node_fallback_output.py，F6 / SPEC §5.5）。

- 不调用生成 LLM；调用 build_fallback 生成“结论声明 + 方向参考（三类真实来源） + 免责声明”；
- 通过 emit_delta 流式输出兜底文本；FINAL 由服务层按 generation_status="fallback" 下发。
"""
from __future__ import annotations  # 延迟类型解析

from typing import Any  # 类型注解

from processor.common.constants import STATUS_FALLBACK  # 输出状态
from processor.query_processor.base import NodeBase, emit_delta  # 节点基类与 DELTA 输出
from processor.query_processor.fallback import build_fallback  # 兜底文本构造


class NodeFallbackOutput(NodeBase):  # i_node 节点
    name = "i_node_fallback_output"  # 节点名

    def process(self, state: dict[str, Any]) -> dict[str, Any]:  # 输出兜底
        from processor.import_processor.validators.manifest_validator import docs_index  # 延迟导入 manifest 索引
        try:  # 读取 manifest（失败时退化为空索引）
            meta_map = docs_index()  # doc_id → 现行版 DocMeta
        except Exception:  # manifest 异常
            meta_map = {}  # 空索引
        qu = state.get("qu")  # 查询理解结果（E5 话术需要）
        reason = state.get("gate_reason") or "no_evidence"  # 兜底原因（no_evidence / model_no_docs）
        outcome = build_fallback(  # 构造兜底输出（仅用权限内候选 + manifest 可访问信息）
            reason,  # 原因
            qu,  # 查询理解
            state.get("rrf_pool") or [],  # 候选池（已做权限过滤）
            meta_map,  # manifest 索引
            question=str(state.get("question") or ""),  # 原问题（关键词）
        )
        emit_delta(state, outcome.stream_text)  # 兜底文本作为 DELTA 流式输出
        return {  # 局部更新
            "answer": outcome.stream_text,  # 最终兜底文本（FINAL.answer）
            "citations": [],  # 兜底不带引用
            "generation_status": STATUS_FALLBACK,  # 状态：fallback
            "decision": "fallback",  # 判定保持/置为 fallback
        }


__all__ = ["NodeFallbackOutput"]  # 对外导出
