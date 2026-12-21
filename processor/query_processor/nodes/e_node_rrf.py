"""e_node：两路结果 RRF 合并去重（e_node_rrf.py，F3 / SPEC §5.2.2）。

- 只融合路 A（原查询）与路 B（HyDE）两路；k=60，排名从 1 起算，两路等权；
- 输出候选池 ≤ RRF_CANDIDATES（默认 20），每个 hit 记录 rrf_score。
"""
from __future__ import annotations  # 延迟类型解析

from dataclasses import replace  # 复制并写入 rrf_score
from typing import Any, Iterable  # 类型注解

from config.app_config import app_config  # 配置（k / 候选上限）
from processor.query_processor.base import NodeBase  # 节点基类


def rrf_merge(  # 通用 RRF 融合函数（独立可测）
    ranked_lists: list[tuple[Iterable[Any], float]],  # [(命中列表, 权重), ...]
    *,
    k: int = 60,  # RRF 平滑常数
    max_results: int = 20,  # 返回条数上限
) -> list[Any]:  # 返回按 RRF 分数降序的命中列表（已写入 rrf_score）
    scores: dict[Any, float] = {}  # chunk_id → RRF 累计分
    docs: dict[Any, Any] = {}  # chunk_id → 首次出现的命中对象
    for hit_list, weight in ranked_lists:  # 遍历每一路
        for rank, hit in enumerate(list(hit_list or []), start=1):  # 排名从 1 起算（SPEC 要求）
            cid = hit.chunk_id  # 主键
            scores[cid] = scores.get(cid, 0.0) + float(weight) / (k + rank)  # 累加 权重/(k+rank)
            docs.setdefault(cid, hit)  # 保留首次出现的对象（元数据相同）
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:max_results]  # 按分数降序截断
    return [replace(docs[cid], rrf_score=round(sc, 8)) for cid, sc in ordered]  # 写回 rrf_score 并返回


class NodeRrf(NodeBase):  # e_node 节点
    name = "e_node_rrf"  # 节点名

    def process(self, state: dict[str, Any]) -> dict[str, Any]:  # 执行 RRF 融合
        hits_a = state.get("route_a_hits") or []  # 路 A 命中
        hits_b = state.get("route_b_hits") or []  # 路 B 命中
        pool = rrf_merge(  # 两路等权融合（HyDE 关闭/失败时路 B 为空，仍正常工作）
            [(hits_a, 1.0), (hits_b, 1.0)],  # 两路与权重
            k=app_config.rrf_k,  # k=60
            max_results=app_config.rrf_candidates,  # 候选上限 20
        )
        return {"rrf_pool": pool}  # 返回候选池


__all__ = ["NodeRrf", "rrf_merge"]  # 对外导出
