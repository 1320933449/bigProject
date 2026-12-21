"""Embedding 配置（embedding_config）。

PRD v0.14：稠密向量走腾讯云 Embedding API（OpenAI 兼容 /v1/embeddings，1024 维）；
稀疏向量走 tcvdb-text BM25Encoder；不再有本地 BGE-M3。
"""
import os  # 读取环境变量
from dataclasses import dataclass  # 数据类

from dotenv import load_dotenv  # 加载 .env

load_dotenv(override=True)  # 启动时加载 .env；override=True 使 .env 优先于系统已有环境变量


@dataclass
class EmbeddingConfig:  # Embedding 配置容器
    api_base: str  # OpenAI 兼容 Embedding 端点基础地址（不含 /embeddings）
    api_key: str  # Embedding API Key（可复用 OPENAI_API_KEY）
    model: str  # 模型名：hunyuan-embedding / kinfra-text-embedding-0.6b
    dim: int  # 向量维度（固定 1024）
    batch_size: int  # 单批送入 API 的文本条数
    timeout: float  # 单次请求超时（秒）
    bm25_lang: str = "zh"  # BM25 默认词典语言（tcvdb-text）
    bm25_encoder_name: str = "tcvdb-text-zh-default"  # BM25 编码器标识（写入 index_meta）


def _load_embedding_config() -> EmbeddingConfig:  # 从环境变量组装配置
    api_key = os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY") or ""  # 优先专用 Key，其次复用混元 Key
    return EmbeddingConfig(  # 构造配置对象
        api_base=(os.getenv("EMBEDDING_API_BASE") or "https://api.hunyuan.cloud.tencent.com/v1").rstrip("/"),  # 默认混元兼容端点
        api_key=api_key,  # API Key（允许为空，由调用时报错）
        model=os.getenv("EMBEDDING_MODEL", "hunyuan-embedding"),  # 默认模型
        dim=int(os.getenv("EMBEDDING_DIM", "1024")),  # 默认 1024 维
        batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "8")),  # 默认每批 8 条
        timeout=float(os.getenv("EMBEDDING_TIMEOUT", "10")),  # 默认 10 秒超时
    )


embedding_config: EmbeddingConfig = _load_embedding_config()  # 全局单例

__all__ = ["EmbeddingConfig", "embedding_config"]  # 对外导出
