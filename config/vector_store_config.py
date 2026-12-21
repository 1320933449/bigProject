"""向量存储配置（vector_store_config）。

默认使用腾讯云向量数据库 VectorDB（tcvectordb）；当 T1.3 验证数组 ACL 过滤不通过时，
可通过 VECTOR_STORE=milvus 切换到回退实现（Milvus 3.0.x + pymilvus 3.0.4）。
"""
import os  # 读取环境变量
from dataclasses import dataclass  # 数据类

from dotenv import load_dotenv  # 加载 .env

load_dotenv()  # 启动时加载环境变量


@dataclass
class VectorStoreConfig:  # 向量库配置容器
    store: str  # 实现类型：tencent_vectordb（默认）/ milvus（回退）
    collection: str  # 集合名（两种实现统一为 kb_chunks_v2）
    # ===== 腾讯云 VectorDB =====
    vectordb_url: str = ""  # 控制台给出的实例访问地址
    vectordb_username: str = "root"  # 访问用户名
    vectordb_key: str = ""  # 访问密钥
    vectordb_database: str = "kb"  # 数据库名
    # ===== 回退 Milvus =====
    milvus_url: str = "http://localhost:19530"  # Milvus 地址（仅回退时使用）
    # ===== 索引元数据 =====
    index_meta_path: str = "data/index_meta.json"  # 索引元数据文件路径


def _load_vector_store_config() -> VectorStoreConfig:  # 从环境变量组装配置
    collection = os.getenv("VECTORDB_COLLECTION") or os.getenv("CHUNKS_COLLECTION") or "kb_chunks_v2"  # 集合名统一
    return VectorStoreConfig(  # 构造配置对象
        store=os.getenv("VECTOR_STORE", "tencent_vectordb").strip().lower(),  # 默认腾讯云 VectorDB
        collection=collection,  # 集合名
        vectordb_url=os.getenv("VECTORDB_URL", ""),  # VectorDB 地址
        vectordb_username=os.getenv("VECTORDB_USERNAME", "root"),  # VectorDB 用户名
        vectordb_key=os.getenv("VECTORDB_KEY", ""),  # VectorDB 密钥
        vectordb_database=os.getenv("VECTORDB_DATABASE", "kb"),  # VectorDB 数据库名
        milvus_url=os.getenv("MILVUS_URL", "http://localhost:19530"),  # 回退 Milvus 地址
        index_meta_path=os.getenv("INDEX_META_PATH", "data/index_meta.json"),  # 索引元数据路径
    )


vector_store_config: VectorStoreConfig = _load_vector_store_config()  # 全局单例

__all__ = ["VectorStoreConfig", "vector_store_config"]  # 对外导出
