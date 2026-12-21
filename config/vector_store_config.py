"""向量存储配置（vector_store_config）。

PRD v0.15：腾讯云 VectorDB 当前未开放，默认使用腾讯云 CVM 自建 Milvus（VECTOR_STORE=milvus，
Milvus 3.0.x + pymilvus 3.0.4）；VectorDB（tcvectordb）实现保留，后续开放后可切回 tencent_vectordb。
"""
import os  # 读取环境变量
from dataclasses import dataclass  # 数据类

from dotenv import load_dotenv  # 加载 .env

load_dotenv(override=True)  # 启动时加载 .env；override=True 使 .env 优先于系统已有环境变量


@dataclass
class VectorStoreConfig:  # 向量库配置容器
    store: str  # 实现类型：milvus（当前默认）/ tencent_vectordb（后期可选）
    collection: str  # 集合名（两种实现统一为 kb_chunks_v2）
    # ===== 腾讯云 VectorDB（后期可选） =====
    vectordb_url: str = ""  # 控制台给出的实例访问地址
    vectordb_username: str = "root"  # 访问用户名
    vectordb_key: str = ""  # 访问密钥
    vectordb_database: str = "kb"  # 数据库名
    # ===== Milvus（当前主用：腾讯云 CVM 自建） =====
    milvus_url: str = "http://localhost:19530"  # Milvus 地址（CVM 公网/内网地址或 SSH 隧道本地端口）
    # ===== 索引元数据 =====
    index_meta_path: str = "data/index_meta.json"  # 索引元数据文件路径


def _load_vector_store_config() -> VectorStoreConfig:  # 从环境变量组装配置
    collection = os.getenv("VECTORDB_COLLECTION") or os.getenv("CHUNKS_COLLECTION") or "kb_chunks_v2"  # 集合名统一
    return VectorStoreConfig(  # 构造配置对象
        store=os.getenv("VECTOR_STORE", "milvus").strip().lower(),  # 默认 Milvus（VectorDB 未开放）
        collection=collection,  # 集合名
        vectordb_url=os.getenv("VECTORDB_URL", ""),  # VectorDB 地址
        vectordb_username=os.getenv("VECTORDB_USERNAME", "root"),  # VectorDB 用户名
        vectordb_key=os.getenv("VECTORDB_KEY", ""),  # VectorDB 密钥
        vectordb_database=os.getenv("VECTORDB_DATABASE", "kb"),  # VectorDB 数据库名
        milvus_url=os.getenv("MILVUS_URL", "http://localhost:19530"),  # Milvus 地址
        index_meta_path=os.getenv("INDEX_META_PATH", "data/index_meta.json"),  # 索引元数据路径
    )


vector_store_config: VectorStoreConfig = _load_vector_store_config()  # 全局单例

__all__ = ["VectorStoreConfig", "vector_store_config"]  # 对外导出
