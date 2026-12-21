"""向量存储工厂（vector_store 包）。

按配置 VECTOR_STORE 返回单例实现：当前默认 MilvusStore（腾讯云 CVM 自建 Milvus）；TencentVectorDBStore 后期可选。
"""
from __future__ import annotations  # 延迟类型解析

from config.vector_store_config import vector_store_config  # 读取向量库配置
from processor.common.constants import STORE_MILVUS, STORE_TENCENT_VECTORDB  # 两种实现标识
from processor.common.vector_store.base import VectorStore, VectorStoreError  # 接口与异常

_store: VectorStore | None = None  # 进程级单例缓存


def get_vector_store() -> VectorStore:  # 获取当前配置对应的向量库实现（懒加载单例）
    global _store  # 允许修改模块级单例
    if _store is not None:  # 已创建过则直接复用
        return _store  # 返回单例
    kind = vector_store_config.store  # 读取配置的实现类型
    if kind == STORE_TENCENT_VECTORDB:  # 腾讯云 VectorDB（后期可选）
        from processor.common.vector_store.tencent_vectordb_store import TencentVectorDBStore  # 延迟导入（避免未装 SDK 时影响其他模块）
        _store = TencentVectorDBStore()  # 构造 VectorDB 实现
    elif kind == STORE_MILVUS:  # 当前默认：自建 Milvus
        from processor.common.vector_store.milvus_store import MilvusStore  # 延迟导入 Milvus 实现
        _store = MilvusStore()  # 构造 Milvus 实现
    else:  # 未知配置值
        raise VectorStoreError("INDEX_META_MISMATCH", f"未知的 VECTOR_STORE 配置：{kind}")  # 明确报错
    return _store  # 返回新创建的实例


def set_vector_store(store: VectorStore | None) -> None:  # 注入/重置单例（测试用 fake 实现）
    global _store  # 允许修改模块级单例
    _store = store  # None 表示下次重新按配置创建


__all__ = ["VectorStore", "VectorStoreError", "get_vector_store", "set_vector_store"]  # 对外导出
