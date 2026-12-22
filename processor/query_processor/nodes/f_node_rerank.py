"""f_node：知识引擎 RunRerank 重排序（f_node_rerank.py，F4 / SPEC §5.2.3、§5.4.2）。

- 输入：rrf_pool（≤20）；按 Query+Docs 总长 ≤ RERANK_MAX_TOTAL_CHARS（2000 字符）截断候选文本后送打分；
- 返回原始分（可为负，不做 sigmoid）；过滤规则：rerank_score ≥ RERANK_SCORE_THRESHOLD（None 不过滤），降序取前 RERANK_TOP_N=5；
- 超时 / 异常 / 返回长度不符 → 降级为 RRF 顺序前 5（无 rerank_score），rerank_degraded=True（E8）；
- 截断只用于打分，reranked_docs 中保留完整 content，生成与引用使用完整原文。
"""
from __future__ import annotations  # 延迟类型解析

from dataclasses import replace  # 复制并写入 rerank_score
from typing import Any  # 类型注解

from config.app_config import app_config  # 配置（阈值 / top_n / 总长上限 / 开关）
from processor.common.schemas import RetrievalHit  # 命中结构
from processor.query_processor.base import NodeBase  # 节点基类
from utils.reranker_http_utils import rerank_documents  # RunRerank 调用工具


def build_rerank_inputs(query: str, pool: list[RetrievalHit], max_total_chars: int = 2000) -> tuple[list[str], list[RetrievalHit]]:  # 构造送打分的截断文本
    n = min(len(pool), 20)  # 候选数（RunRerank 最多 60，这里最多 20）
    if n == 0:  # 没有候选
        return [], []  # 返回空
    q = (query or "")[:max_total_chars]  # 查询最多占满总预算
    budget = max_total_chars - len(q)  # 留给文档的字符预算
    while n > 1 and budget // n < 60:  # 单条预算 < 60 字符时从池尾移除候选，直到满足下限
        n -= 1  # 减少候选数
    per_doc = budget // n if n else 0  # 每条候选的字符预算
    if per_doc < 1:  # 预算不足（查询过长）
        raise ValueError("RunRerank 字符预算不足")  # 交由上层降级
    used = pool[:n]  # 实际参与打分的候选
    docs = [((h.section_title or "") + "\n" + (h.content or ""))[:per_doc] for h in used]  # 每条截断到 per_doc 字符
    if len(q) + sum(len(d) for d in docs) > max_total_chars:  # 二次保护：总长绝不超过上限
        raise ValueError("RunRerank 输入超过总长上限")  # 交由上层降级
    return docs, used  # 返回截断文本与对应候选


class NodeRerank(NodeBase):  # f_node 节点
    name = "f_node_rerank"  # 节点名

    def process(self, state: dict[str, Any]) -> dict[str, Any]:  # 执行重排
        cfg = app_config  # 配置别名
        pool: list[RetrievalHit] = list(state.get("rrf_pool") or [])  # RRF 候选池
        top_n = cfg.rerank_top_n  # 保留条数（默认 5）
        if not pool:  # 没有候选
            return {"reranked_docs": [], "rerank_degraded": False, "rerank_raw_scores": []}  # 空结果（h_node 会判兜底）
        if not cfg.enable_rerank:  # 关闭重排（消融对比用）
            return {"reranked_docs": pool[:top_n], "rerank_degraded": False, "rerank_raw_scores": []}  # 直接取 RRF 前 top_n
        qu = state.get("qu")  # 查询理解结果
        query = (qu.rewritten_query if qu else "") or state.get("question", "")  # 重排查询文本
        try:  # ===== 截断 + 调 RunRerank + 校验 =====
            docs, used = build_rerank_inputs(query, pool, cfg.rerank_max_total_chars)  # 构造送打分文本
            scores = rerank_documents(query, docs)  # 调用知识引擎 RunRerank（原始分）
            if len(scores) != len(used):  # 返回条数必须一致
                raise ValueError(f"RunRerank 返回条数不符：{len(scores)} != {len(used)}")  # 触发降级
            scored = [replace(h, rerank_score=float(s)) for h, s in zip(used, scores)]  # 写回原始分（保留完整 content）
        except Exception:  # 超时 / 异常 / 返回不符 → E8 降级：RRF 顺序前 top_n
            return {"reranked_docs": pool[:top_n], "rerank_degraded": True, "rerank_raw_scores": []}  # 降级结果（无 rerank_score）

        scored.sort(key=lambda h: h.rerank_score if h.rerank_score is not None else float("-inf"), reverse=True)  # 按原始分降序
        raw_scores = [float(h.rerank_score) for h in scored[:top_n] if h.rerank_score is not None]  # 阈值过滤前 top_n 原始分（阈值标定用）
        threshold = cfg.rerank_score_threshold  # 原始分阈值（None 表示不过滤）
        if threshold is not None:  # 配置了阈值才过滤
            scored = [h for h in scored if (h.rerank_score or 0.0) >= threshold]  # 低于阈值的片段被过滤
        kept = scored[:top_n]  # 取前 top_n
        return {"reranked_docs": kept, "rerank_degraded": False, "rerank_raw_scores": raw_scores}  # 返回重排结果与原始分


__all__ = ["NodeRerank", "build_rerank_inputs"]  # 对外导出
