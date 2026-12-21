"""查询工作流状态（QueryGraphState，SPEC §5 表格）。

所有节点接收完整 state、返回“局部更新字典”（LangGraph 会按 key 合并）。
"""
from __future__ import annotations  # 延迟类型解析

from typing import Any, Callable, Optional, TypedDict  # 类型注解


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
    # ===== 检索（b/c/e/f/h）=====
    route_a_hits: list  # 路 A（原查询）命中列表 list[RetrievalHit]
    route_b_hits: list  # 路 B（HyDE）命中列表
    degraded_flags: list  # 降级标记（HYDE_DEGRADED / SPARSE_OFF / HYDE_OFF / ...）
    rrf_pool: list  # RRF 合并后的候选池（≤20）
    reranked_docs: list  # 重排后保留的片段（≤5，含 rerank_score）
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
    timings: dict  # 各节点耗时（毫秒）
