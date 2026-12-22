"""c_node：路 B（HyDE 假设性文档）混合检索（与路 A 并行执行）。

- HyDE：LLM 生成假设性回答范本（默认超时 4.0s；提示词限 120 字，hy4-flash 关思考后约 1.8-2.8s）→ 用「原问题 + 假设性文档」做向量化与检索；
- 失败 / 超时 / 空返回 → 返回空列表并标记 HYDE_DEGRADED（E6，不阻塞 RRF）；
- 关闭 HyDE（ENABLE_HYDE=false）→ 返回空列表并标记 HYDE_OFF。
"""
from __future__ import annotations  # 延迟类型解析

from typing import Any

from config.app_config import app_config  # 全局配置
from processor.common.error_codes import KBError  # 统一错误（本节点吞掉异常转降级）
from processor.common.schemas import UserContext  # 类型
from processor.common.vector_store import get_vector_store  # 向量库适配层
from processor.query_processor.acl_expr import build_filter_expr  # 权限过滤表达式
from processor.query_processor.base import NodeBase  # 节点基类
from processor.query_processor.prompt.search_embedding_hyde import HYDE_PROMPT  # 沿用骨架 HyDE 提示词
from utils.embedding_utils import embed_query  # 查询向量化
from utils.llm_utils import get_llm_client  # LLM 客户端


class NodeSearchEmbeddingHyde(NodeBase):  # 路 B 召回节点
    name = "c_node_search_embedding_hyde"  # 节点名

    def process(self, state: dict[str, Any]) -> dict[str, Any]:  # 执行路 B 召回
        flags = list(state.get("degraded_flags") or [])  # 继承已有降级标记
        cfg = app_config  # 配置别名
        qu = state.get("qu")  # 查询理解结果
        user = state.get("user")  # 当前用户
        if not cfg.enable_hyde:  # 关闭 HyDE
            flags.append("HYDE_OFF")  # 标记关闭
            return {"route_b_hits": [], "degraded_flags": flags}  # 不产生路 B 命中
        if qu is None or user is None:  # 缺少必要输入
            flags.append("HYDE_DEGRADED")  # 记降级
            return {"route_b_hits": [], "degraded_flags": flags}  # 返回空
        query_text = qu.rewritten_query or state.get("question", "")  # 改写后的查询
        try:  # ===== 生成假设性文档（超时 1.8s，max_retries=0）=====
            llm = get_llm_client(timeout=cfg.hyde_timeout, max_retries=0)  # HyDE 专用客户端（带超时）
            hyde_doc = (llm.invoke(HYDE_PROMPT.format(rewritten_query=query_text)).content or "").strip()  # 生成假设性文本
            if not hyde_doc:  # 空返回视为失败
                raise ValueError("HyDE 返回为空")  # 走降级
            # ===== 用「原问题 + 假设性文档」向量化并做同口径混合检索 =====
            store = get_vector_store()  # 向量库实现
            status_scope = str(state.get("retrieval_status") or "active")  # 与路 A 相同的检索状态（active/archived）
            filter_expr = build_filter_expr(user, qu.filter_models, store.kind, status=status_scope)  # 与路 A 相同的状态/权限/型号过滤
            emb = embed_query(query_text + "\n" + hyde_doc)  # 拼接后向量化（dense + BM25 encode_queries）
            dense, sparse = emb["dense"][0], emb["sparse"][0]  # 取出向量
            if cfg.enable_sparse:  # 混合检索
                hits = store.hybrid_search(  # 同路 A 的口径
                    dense, sparse, filter_expr,  # 向量与过滤
                    top_k_dense=cfg.top_k_dense, top_k_sparse=cfg.top_k_sparse,  # 召回数
                    limit=cfg.rrf_candidates, weights=cfg.hybrid_weights,  # 条数与权重
                )
            else:  # 仅稠密
                hits = store.dense_search(dense, filter_expr, limit=cfg.top_k_dense)  # 纯稠密召回
            return {"route_b_hits": hits, "degraded_flags": flags}  # 返回路 B 命中
        except (Exception, KBError):  # 任何失败（LLM 超时 / 空 / 向量化 / 向量库）都降级，不阻塞主流程
            flags.append("HYDE_DEGRADED")  # 标记降级
            return {"route_b_hits": [], "degraded_flags": flags}  # 返回空列表


__all__ = ["NodeSearchEmbeddingHyde"]  # 对外导出
