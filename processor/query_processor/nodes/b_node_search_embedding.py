"""b_node：路 A（原查询）混合检索（腾讯云 Embedding + BM25 + VectorStore.hybrid_search）。

- 过滤表达式：status=active + 权限（ACL）+ 可选型号，先过滤后召回；
- 关闭稀疏（ENABLE_SPARSE=false）时退化为仅稠密检索；
- Embedding / BM25 / 向量库异常 → KBError(RETRIEVAL_UNAVAILABLE / KB_EMPTY)（服务层转 SSE ERROR，E7）。
"""
from __future__ import annotations  # 延迟类型解析

from typing import Any

from config.app_config import app_config  # 全局配置（top_k / 权重 / 开关）
from processor.common.error_codes import KBError, KB_EMPTY, RETRIEVAL_UNAVAILABLE  # 错误码
from processor.common.vector_store import VectorStoreError, get_vector_store  # 向量库适配层
from processor.query_processor.acl_expr import build_filter_expr  # 权限过滤表达式构造
from processor.query_processor.base import NodeBase  # 节点基类
from utils.embedding_utils import EmbeddingUnavailable, embed_query  # 查询向量化（腾讯云 Embedding + BM25）


def _retrieval_error(exc: Exception) -> KBError:  # 把底层异常转成统一业务错误（E7）
    if isinstance(exc, KBError):  # 已是业务错误
        return exc  # 透传
    if isinstance(exc, VectorStoreError):  # 向量库适配层异常
        code = KB_EMPTY if exc.code == KB_EMPTY else RETRIEVAL_UNAVAILABLE  # 保留 KB_EMPTY，其余归为检索不可用
        return KBError(code, exc.message)  # 包装
    return KBError(RETRIEVAL_UNAVAILABLE, f"检索服务暂时不可用，请稍后重试：{exc}")  # 其他异常统一 E7


class NodeSearchEmbedding(NodeBase):  # 路 A 召回节点
    name = "b_node_search_embedding"  # 节点名

    def process(self, state: dict[str, Any]) -> dict[str, Any]:  # 执行路 A 召回
        qu = state.get("qu")  # 查询理解结果
        user = state.get("user")  # 当前用户（UserContext）
        if qu is None or user is None:  # 缺少必要输入
            raise KBError(RETRIEVAL_UNAVAILABLE, "缺少查询理解结果或用户上下文")  # 明确报错
        query_text = qu.rewritten_query or state.get("question", "")  # 用改写后的查询
        cfg = app_config  # 配置别名
        try:  # 串联向量化与检索，统一转错误
            store = get_vector_store()  # 向量库实现（默认 VectorDB）
            status_scope = str(state.get("retrieval_status") or "active")  # 检索状态：默认 active；历史查询为 archived
            filter_expr = build_filter_expr(user, qu.filter_models, store.kind, status=status_scope)  # 生成状态/权限/型号过滤表达式
            emb = embed_query(query_text)  # 查询向量化（dense 1024 + sparse BM25 encode_queries）
            dense = emb["dense"][0]  # 稠密查询向量
            sparse = emb["sparse"][0]  # 稀疏查询向量
            if cfg.enable_sparse:  # 混合检索模式
                hits = store.hybrid_search(  # 路内：稠密 + 稀疏 + WeightedRerank
                    dense, sparse, filter_expr,  # 向量与过滤表达式
                    top_k_dense=cfg.top_k_dense, top_k_sparse=cfg.top_k_sparse,  # 各分支召回数（默认 20/20）
                    limit=cfg.rrf_candidates, weights=cfg.hybrid_weights,  # 返回条数与融合权重（0.8/0.2）
                )
            else:  # 关闭稀疏：仅稠密检索
                hits = store.dense_search(dense, filter_expr, limit=cfg.top_k_dense)  # 纯稠密召回
        except (EmbeddingUnavailable, VectorStoreError, KBError) as exc:  # 已分类异常
            raise _retrieval_error(exc) from exc  # 转统一错误（E7）
        except Exception as exc:  # 未预期异常
            raise KBError(RETRIEVAL_UNAVAILABLE, f"检索服务暂时不可用，请稍后重试：{exc}") from exc  # E7
        flags = [] if cfg.enable_sparse else ["SPARSE_OFF"]  # 记录降级/开关标记
        return {"route_a_hits": hits, "degraded_flags": flags}  # 返回路 A 命中（局部更新）


__all__ = ["NodeSearchEmbedding"]  # 对外导出
