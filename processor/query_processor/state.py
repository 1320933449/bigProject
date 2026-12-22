"""查询工作流状态（QueryGraphState，SPEC §5 表格）。

所有节点接收完整 state、返回“局部更新字典”（LangGraph 会按 key 合并）。
注意：并行分支（b_node 路 A ∥ c_node 路 B HyDE）会同时写 degraded_flags 与 timings，
因此这两个 key 用 Annotated 声明合并器（去重保序 / 字典合并），避免 LangGraph 并发写入报错。
"""
from __future__ import annotations  # 延迟类型解析

from typing import Annotated, Any, Callable, Optional, TypedDict  # 类型注解（Annotated 用于声明 reducer）


def _merge_flags(left: list, right: list) -> list:  # 并行节点同时写 degraded_flags 时的合并器
    merged = list(left or [])  # 复制已有标记
    for flag in (right or []):  # 逐个合并新标记
        if flag not in merged:  # 去重
            merged.append(flag)  # 追加
    return merged  # 返回合并结果


def _merge_timings(left: dict, right: dict) -> dict:  # 并行节点同时写 timings 时的合并器
    merged = dict(left or {})  # 复制已有耗时
    merged.update(right or {})  # 合并新耗时（节点名不冲突）
    return merged  # 返回合并结果


class QueryGraphState(TypedDict, total=False):  # 查询图状态（total=False 允许局部字段）
    # ===== 输入上下文 =====
    run_id: str  # 本次问答的追踪 ID
    user: Any  # UserContext（登录用户，每轮实时读取）
    session_id: str  # 会话 ID
    question: str  # 用户原始问题
    history: list  # list[Turn] 最近 N 条历史（仅用于指代改写）
    emit: Optional[Callable[[str, dict], None]]  # 流式事件回调（None 时走 SSE 队列）
    is_stream: bool  # 是否流式输出
    # ===== 查询理解（a_node）=====
    rewritten_query: str  # 指代消解 / 改写后的查询
    qu: Any  # QueryUnderstanding
    retrieval_status: str  # 检索状态范围：active（默认现行版）/ archived（历史版本，自动识别且有权）
    # ===== 检索（b/c/e/f/h）=====
    route_a_hits: list  # 路 A（原查询）命中列表 list[RetrievalHit]
    route_b_hits: list  # 路 B（HyDE）命中列表
    degraded_flags: Annotated[list, _merge_flags]  # 降级标记（并行节点追加时去重合并）
    rrf_pool: list  # RRF 合并后的候选池（≤20）
    reranked_docs: list  # 重排后保留的片段（≤5，含 rerank_score）
    rerank_raw_scores: list  # 阈值过滤前 top_n 的重排原始分（阈值标定用）
    rerank_degraded: bool  # 重排是否降级
    decision: str  # 证据判定结果：answer / fallback
    gate_reason: str  # 判定原因：ok / no_evidence / model_no_docs
    # ===== 生成 / 兜底（g/i）=====
    answer: str  # 最终权威答案文本（answered 为校验后答案；fallback 为兜底文案）
    citations: list  # 有效引用列表（list[dict]：Citation 字段）
    generation_status: str  # answered / fallback
    # ===== 错误（服务层组装 ERROR 事件）=====
    error_code: str  # 错误码（SPEC §4.1）
    error_message: str  # 错误中文说明
    partial_answer: str  # 已输出的部分文本（E10）
    # ===== 观测 =====
    timings: Annotated[dict, _merge_timings]  # 各节点耗时（毫秒，并行节点字典合并）
