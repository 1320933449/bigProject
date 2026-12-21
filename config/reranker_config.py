"""Rerank 配置（reranker_config）。

PRD v0.14：重排使用腾讯云知识引擎原子能力 RunRerank（lkeap.tencentcloudapi.com）；
返回原始分（实数，可负，越大越相关），不做 sigmoid 归一化。
"""
import os  # 读取环境变量
from dataclasses import dataclass  # 数据类

from dotenv import load_dotenv  # 加载 .env

load_dotenv(override=True)  # 启动时加载 .env；override=True 使 .env 优先于系统已有环境变量


@dataclass
class RerankerConfig:  # Rerank 配置容器
    secret_id: str  # 腾讯云 SecretId（TC3 鉴权）
    secret_key: str  # 腾讯云 SecretKey（TC3 鉴权）
    region: str  # 地域：ap-guangzhou / ap-beijing（RunRerank 仅支持这两个）
    model: str  # 模型名：lke-reranker-base
    timeout: float  # 调用超时（秒）
    max_total_chars: int  # Query + Docs 总字符上限（RunRerank 限制 2000）
    top_n: int  # 重排后保留条数
    score_threshold: float | None  # 原始分阈值（None 表示不过滤，由评测集标定后配置）
    cliff_enabled: bool  # 是否启用骨架断崖截断（本期默认关闭）


def _load_reranker_config() -> RerankerConfig:  # 从环境变量组装配置
    raw_threshold = os.getenv("RERANK_SCORE_THRESHOLD", "")  # 阈值允许留空
    threshold = float(raw_threshold) if raw_threshold.strip() != "" else None  # 空串 → None（不过滤）
    return RerankerConfig(  # 构造配置对象
        secret_id=os.getenv("TENCENTCLOUD_SECRET_ID", ""),  # 腾讯云 SecretId
        secret_key=os.getenv("TENCENTCLOUD_SECRET_KEY", ""),  # 腾讯云 SecretKey
        region=os.getenv("RERANK_REGION") or os.getenv("TENCENTCLOUD_REGION", "ap-guangzhou"),  # 默认广州
        model=os.getenv("RERANK_MODEL", "lke-reranker-base"),  # 默认模型
        timeout=float(os.getenv("RERANK_TIMEOUT", "1.5")),  # 默认 1.5 秒超时
        max_total_chars=int(os.getenv("RERANK_MAX_TOTAL_CHARS", "2000")),  # 总长上限 2000 字符
        top_n=int(os.getenv("RERANK_TOP_N", "5")),  # 默认保留 5 条
        score_threshold=threshold,  # 原始分阈值
        cliff_enabled=os.getenv("RERANK_CLIFF_ENABLED", "false").strip().lower() in ("1", "true", "yes"),  # 断崖开关
    )


reranker_config: RerankerConfig = _load_reranker_config()  # 全局单例

__all__ = ["RerankerConfig", "reranker_config", "_load_reranker_config"]  # 对外导出
