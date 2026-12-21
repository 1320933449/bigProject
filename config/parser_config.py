"""文档解析配置（parser_config）。

PRD v0.14：文档解析为本地 PyMuPDF，仅支持文本型 PDF（有文字层）；本期无 OCR、无 COS。
"""
import os  # 读取环境变量
from dataclasses import dataclass  # 数据类

from dotenv import load_dotenv  # 加载 .env

load_dotenv(override=True)  # 启动时加载 .env；override=True 使 .env 优先于系统已有环境变量


@dataclass
class ParserConfig:  # 解析配置容器
    parser: str = "pymupdf"  # 解析器类型（本期唯一：pymupdf）
    timeout_s: float = 120.0  # 单文档解析超时（秒）
    retry: int = 1  # 失败重试次数
    cache_root: str = "data/parsed"  # 解析产物缓存根目录
    min_text_chars: int = 20  # 全文字层有效字符数下限（低于则判为无文字层/扫描件）
    parser_version: str = "pymupdf-v1"  # 解析器版本（参与缓存键）


def _load_parser_config() -> ParserConfig:  # 从环境变量组装配置
    return ParserConfig(  # 构造配置对象
        parser=os.getenv("PDF_PARSER", "pymupdf").strip().lower(),  # 默认 pymupdf
        timeout_s=float(os.getenv("PARSE_TIMEOUT", "120")),  # 解析超时
        retry=int(os.getenv("PARSE_MAX_RETRY", "1")),  # 重试次数
        cache_root=os.getenv("DATA_PARSED_DIR", "data/parsed"),  # 缓存根目录
        min_text_chars=int(os.getenv("PARSE_MIN_TEXT_CHARS", "20")),  # 无文字层阈值
    )


parser_config: ParserConfig = _load_parser_config()  # 全局单例

__all__ = ["ParserConfig", "parser_config"]  # 对外导出
