"""重排调用工具（reranker_http_utils）。

PRD v0.14：调用腾讯云知识引擎原子能力 RunRerank，返回原始分（可为负，越大越相关）；
不再使用 DashScope TextReRank，也不再自建 BGE-Rerank 服务。
"""
from __future__ import annotations  # 延迟类型解析

from config.reranker_config import reranker_config  # 重排配置（地域/模型/超时/凭证）
from utils.tencent_cloud_utils import run_rerank_api  # 腾讯云 TC3 调用封装


def rerank_documents(query: str, documents: list[str]) -> list[float]:  # 对候选文档打分，返回与输入顺序一致的原始分
    if not documents:  # 没有候选时
        return []  # 直接返回空列表
    cfg = reranker_config  # 取当前配置
    return run_rerank_api(  # 调用 RunRerank 接口
        query=query,  # 重排查询
        docs=documents,  # 候选文本（调用方已按 2000 字符预算截断）
        model=cfg.model,  # 模型名（lke-reranker-base）
        region=cfg.region,  # 地域（ap-guangzhou / ap-beijing）
        secret_id=cfg.secret_id,  # 腾讯云 SecretId
        secret_key=cfg.secret_key,  # 腾讯云 SecretKey
        timeout=cfg.timeout,  # 超时（默认 1.5s）
    )


__all__ = ["rerank_documents"]  # 对外导出
