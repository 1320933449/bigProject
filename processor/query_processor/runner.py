"""查询流水线调用助手（query_processor/runner.py）。

给 CLI（retrieve / ask / eval）与 Web 服务共用的入口函数：
- build_initial_state：组装初始状态（用户、问题、历史、emit 回调、run_id）；
- run_query：跑完整 LangGraph 工作流并返回最终状态（含 answer/citations/generation_status/timings）；
- run_retrieval_only：只跑到证据判定（不生成，供 cli retrieve 调试与离线评测使用）。
"""
from __future__ import annotations  # 延迟类型解析

import uuid  # 生成 run_id
from typing import Any, Callable, Optional  # 类型注解

from processor.common.schemas import UserContext  # 用户上下文
from processor.query_processor.main_graph import KBQueryWorkflow  # 完整工作流
from processor.query_processor.nodes.a_node_query_understand import NodeQueryUnderstand  # a
from processor.query_processor.nodes.b_node_search_embedding import NodeSearchEmbedding  # b
from processor.query_processor.nodes.c_node_search_embedding_hyde import NodeSearchEmbeddingHyde  # c
from processor.query_processor.nodes.e_node_rrf import NodeRrf  # e
from processor.query_processor.nodes.f_node_rerank import NodeRerank  # f
from processor.query_processor.nodes.h_node_evidence_gate import NodeEvidenceGate  # h


def new_run_id() -> str:  # 生成一次问答的 run_id
    return uuid.uuid4().hex  # 32 位十六进制随机串


def build_initial_state(  # 组装工作流初始状态
    user: UserContext,  # 当前登录用户
    question: str,  # 用户问题
    *,
    session_id: Optional[str] = None,  # 会话 ID（默认 cli 会话）
    run_id: Optional[str] = None,  # 追踪 ID（默认自动生成）
    history: Optional[list] = None,  # 历史消息（Turn / dict 列表；仅用于指代改写）
    emit: Optional[Callable[[str, dict], None]] = None,  # 流式事件回调（CLI / 测试）
    is_stream: bool = False,  # 是否流式
) -> dict[str, Any]:  # 返回初始状态字典
    return {  # 与 QueryGraphState 字段一致
        "run_id": run_id or new_run_id(),  # 追踪 ID
        "user": user,  # 用户上下文
        "session_id": session_id or "cli",  # 会话 ID
        "question": question,  # 用户问题
        "history": list(history or []),  # 历史（仅用于指代）
        "emit": emit,  # 事件回调（可空：空时走 SSE 队列）
        "is_stream": is_stream,  # 流式标记
        "timings": {},  # 节点耗时字典（由节点累加）
        "degraded_flags": [],  # 降级标记列表（由节点追加）
    }


def _apply(state: dict[str, Any], update: Optional[dict[str, Any]]) -> dict[str, Any]:  # 把节点局部更新合并回状态
    if update:  # 有更新
        state.update(update)  # 合并（同 key 覆盖）
    return state  # 返回状态


def run_query(  # 跑完整查询工作流（含生成 / 兜底）
    user: UserContext,  # 当前用户
    question: str,  # 用户问题
    *,
    session_id: Optional[str] = None,  # 会话 ID
    history: Optional[list] = None,  # 历史消息
    emit: Optional[Callable[[str, dict], None]] = None,  # 事件回调
    is_stream: bool = False,  # 是否流式
    run_id: Optional[str] = None,  # 追踪 ID
) -> dict[str, Any]:  # 返回最终状态
    state = build_initial_state(  # 组装初始状态
        user, question, session_id=session_id, run_id=run_id,  # 必要参数
        history=history, emit=emit, is_stream=is_stream,  # 可选参数
    )
    workflow = KBQueryWorkflow()  # 构造工作流
    return workflow.run(state, stream=False) or state  # 执行并返回最终状态


def run_retrieval_only(  # 只跑到证据判定（不调用生成 LLM；供 cli retrieve / 评测调试）
    user: UserContext,  # 当前用户
    question: str,  # 用户问题
    *,
    history: Optional[list] = None,  # 历史消息
    emit: Optional[Callable[[str, dict], None]] = None,  # 事件回调（本模式一般不产生 DELTA）
) -> dict[str, Any]:  # 返回合并后的状态（含 qu/routes/rrf_pool/reranked_docs/decision）
    state = build_initial_state(user, question, session_id="cli-retrieve", history=history, emit=emit)  # 初始状态
    _apply(state, NodeQueryUnderstand()(state))  # a：查询理解
    qu = state.get("qu")  # 取理解结果
    if state.get("decision") == "fallback" or (qu is not None and getattr(qu, "model_status", "none") == "absent"):  # E5 型号无文档 / E21 无权历史版本：不进入检索
        state.update({"decision": "fallback", "route_a_hits": [], "route_b_hits": [], "rrf_pool": [], "reranked_docs": []})  # 直接兜底
        state.setdefault("gate_reason", "model_no_docs")  # 保留 a_node 设置的 gate_reason（history_forbidden / model_no_docs）
        return state  # 返回
    _apply(state, NodeSearchEmbedding()(state))  # b：路 A
    _apply(state, NodeSearchEmbeddingHyde()(state))  # c：路 B（顺序执行，结果与并行一致，仅用于调试）
    _apply(state, NodeRrf()(state))  # e：RRF
    _apply(state, NodeRerank()(state))  # f：重排
    _apply(state, NodeEvidenceGate()(state))  # h：证据判定
    return state  # 返回最终检索态


__all__ = ["new_run_id", "build_initial_state", "run_query", "run_retrieval_only"]  # 对外导出
