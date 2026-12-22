"""全局运行配置（app_config）。

所有参数来自环境变量（.env），未设置时使用默认值；集中在此处便于统一调整。
"""
import os  # 读取环境变量
from dataclasses import dataclass  # 数据类装饰器

from dotenv import load_dotenv  # 加载 .env 文件

load_dotenv(override=True)  # 启动时加载 .env；override=True 使 .env 优先于系统已有环境变量


def _env_str(name: str, default: str) -> str:  # 读取字符串配置的小工具
    raw = os.getenv(name)  # 取环境变量原始值
    return default if raw is None or raw == "" else raw  # 未配置或空串时回退默认值


def _env_bool(name: str, default: bool) -> bool:  # 读取布尔配置的小工具
    raw = os.getenv(name)  # 取环境变量原始值
    if raw is None or raw.strip() == "":  # 未配置或空串时
        return default  # 返回默认值
    return raw.strip().lower() in ("1", "true", "yes", "on")  # 常见真值写法都算 True


def _env_int(name: str, default: int) -> int:  # 读取整数配置的小工具
    raw = os.getenv(name)  # 取环境变量原始值
    return default if raw is None or raw.strip() == "" else int(raw)  # 空则默认，否则转 int


def _env_float(name: str, default: float | None) -> float | None:  # 读取浮点配置的小工具
    raw = os.getenv(name)  # 取环境变量原始值
    if raw is None or raw.strip() == "":  # 未配置或留空时
        return default  # 返回默认值（允许 None，如未标定的阈值）
    return float(raw)  # 转成 float


def _env_weights(name: str, default: tuple[float, float]) -> tuple[float, float]:  # 读取“0.8,0.2”形式的权重
    raw = os.getenv(name)  # 取环境变量原始值
    if raw is None or raw.strip() == "":  # 未配置时
        return default  # 用默认权重
    parts = [float(x) for x in raw.split(",")]  # 逗号分隔并转成浮点数
    return (parts[0], parts[1]) if len(parts) == 2 else default  # 仅当恰有两个值时采用


@dataclass
class AppConfig:  # 全局运行参数容器（字段默认值即 PRD/SPEC 默认值）
    # ===== 路径 =====
    data_dir: str = "data"  # 运行数据根目录
    raw_dir: str = "data/raw"  # 原始 PDF 存放目录
    parsed_dir: str = "data/parsed"  # 解析产物缓存根目录
    report_dir: str = "data/ingest_reports"  # 入库报告输出目录
    eval_report_dir: str = "data/eval_reports"  # 评测报告输出目录
    lock_dir: str = "data/.locks"  # 导入文件锁目录
    upload_dir: str = "data/uploads"  # 上传待审核区（PDF + 审核记录 JSON，PRD v0.17）
    index_meta_path: str = "data/index_meta.json"  # 索引元数据文件路径
    manifest_path: str = "manifests/docs.yaml"  # 文档清单路径
    users_path: str = "config/users.yaml"  # 用户表路径
    # ===== 切块 =====
    chunk_strategy: str = "structure"  # 默认切片策略：结构感知（structure / recursive）
    chunk_max_chars: int = 500  # 单块最大字符数
    chunk_min_chars: int = 300  # 同章节短块向后合并的下限
    chunk_overlap: int = 80  # 递归切分的相邻重叠字符数
    # ===== 解析 =====
    pdf_parser: str = "pymupdf"  # 本期唯一解析器：本地 PyMuPDF（无 OCR）
    parse_timeout: float = 120.0  # 单文档解析超时秒数
    parse_max_retry: int = 1  # 解析失败后的重试次数
    parse_min_text_chars: int = 20  # 全文有效字符数低于该值 → 判定为无文字层（扫描件）
    parser_version: str = "pymupdf-v1"  # 解析器版本号（参与解析缓存键）
    # ===== 检索 =====
    top_k_dense: int = 20  # 每个路由内稠密向量召回数量
    top_k_sparse: int = 20  # 每个路由内稀疏向量召回数量
    hybrid_weights: tuple[float, float] = (0.8, 0.2)  # 路内稠密/稀疏融合权重
    rrf_candidates: int = 20  # 两路 RRF 合并后的候选池上限
    rrf_k: int = 60  # RRF 平滑常数 k
    enable_sparse: bool = True  # 是否启用稀疏（BM25）检索
    enable_hyde: bool = True  # 是否启用 HyDE 路
    enable_rerank: bool = True  # 是否启用 RunRerank 重排
    rerank_top_n: int = 5  # 重排后保留条数
    rerank_max_total_chars: int = 2000  # RunRerank 的 Query+Docs 总长上限（字符）
    rerank_score_threshold: float | None = None  # 原始分阈值（None 表示不过滤，需评测集标定）
    rerank_cliff_enabled: bool = False  # 骨架断崖截断（本期默认停用）
    # ===== 超时与长度 =====
    rewrite_timeout: float = 1.5  # 查询改写 LLM 超时（秒）
    hyde_timeout: float = 4.0  # HyDE 生成 LLM 超时（秒；实测 hy4-flash 关思考后约 1.8-2.8s）
    rerank_timeout: float = 1.5  # RunRerank 调用超时（秒）
    llm_first_token_timeout: float = 10.0  # 生成 LLM 连接/首包超时（秒）
    embedding_timeout: float = 10.0  # 腾讯云 Embedding API 超时（秒）
    max_question_chars: int = 1000  # 用户问题最大长度（字符）
    history_window: int = 10  # 多轮改写读取的历史消息条数
    enable_history: bool = True  # 是否启用多轮历史
    max_context_chars: int = 12000  # 组装 Prompt 的上下文最大字符数
    # ===== 停用开关 =====
    enable_web_search: bool = False  # 联网搜索（本期停用）
    enable_image_caption: bool = False  # 图片摘要（本期停用）
    prompt_version: str = "v1"  # 提示词版本标识（写入报告与缓存键）


def _load_from_env() -> AppConfig:  # 从环境变量构造 AppConfig
    return AppConfig(  # 仅覆盖需要外部配置的项，其余用默认值
        raw_dir=_env_str("DATA_RAW_DIR", "data/raw"),  # 原始 PDF 目录（可选覆盖）
        parsed_dir=_env_str("DATA_PARSED_DIR", "data/parsed"),  # 解析缓存目录（可选覆盖）
        upload_dir=_env_str("UPLOADS_DIR", "data/uploads"),  # 上传待审核区目录（可选覆盖）
        chunk_strategy=_env_str("CHUNK_STRATEGY", "structure"),  # 切片策略
        chunk_max_chars=_env_int("CHUNK_MAX_CHARS", 500),  # 切块上限
        chunk_min_chars=_env_int("CHUNK_MIN_CHARS", 300),  # 切块下限
        chunk_overlap=_env_int("CHUNK_OVERLAP", 80),  # 递归重叠
        pdf_parser=_env_str("PDF_PARSER", "pymupdf"),  # PDF 解析器（固定 PyMuPDF）
        parse_timeout=_env_float("PARSE_TIMEOUT", 120.0),  # 解析超时
        parse_max_retry=_env_int("PARSE_MAX_RETRY", 1),  # 解析重试次数
        parse_min_text_chars=_env_int("PARSE_MIN_TEXT_CHARS", 20),  # 无文字层判定阈值
        top_k_dense=_env_int("TOP_K_DENSE", 20),  # 稠密召回数
        top_k_sparse=_env_int("TOP_K_SPARSE", 20),  # 稀疏召回数
        hybrid_weights=_env_weights("HYBRID_WEIGHTS", (0.8, 0.2)),  # 混合检索权重
        rrf_candidates=_env_int("RRF_CANDIDATES", 20),  # RRF 候选池大小
        enable_sparse=_env_bool("ENABLE_SPARSE", True),  # 稀疏检索开关
        enable_hyde=_env_bool("ENABLE_HYDE", True),  # HyDE 开关
        enable_rerank=_env_bool("ENABLE_RERANK", True),  # 重排开关
        rerank_top_n=_env_int("RERANK_TOP_N", 5),  # 重排保留条数
        rerank_max_total_chars=_env_int("RERANK_MAX_TOTAL_CHARS", 2000),  # RunRerank 总长上限
        rerank_score_threshold=_env_float("RERANK_SCORE_THRESHOLD", None),  # 重排阈值（可空）
        rerank_cliff_enabled=_env_bool("RERANK_CLIFF_ENABLED", False),  # 断崖截断开关
        rewrite_timeout=_env_float("REWRITE_TIMEOUT", 1.5),  # 改写超时
        hyde_timeout=_env_float("HYDE_TIMEOUT", 4.0),  # HyDE 超时（默认 4s）
        rerank_timeout=_env_float("RERANK_TIMEOUT", 1.5),  # 重排超时
        llm_first_token_timeout=_env_float("LLM_FIRST_TOKEN_TIMEOUT", 10.0),  # 生成首包超时
        embedding_timeout=_env_float("EMBEDDING_TIMEOUT", 10.0),  # Embedding 超时
        max_question_chars=_env_int("MAX_QUESTION_CHARS", 1000),  # 问题最大长度
        history_window=_env_int("HISTORY_WINDOW", 10),  # 历史窗口
        enable_history=_env_bool("ENABLE_HISTORY", True),  # 多轮历史开关
        enable_web_search=_env_bool("ENABLE_WEB_SEARCH", False),  # 联网搜索（停用）
        enable_image_caption=_env_bool("ENABLE_IMAGE_CAPTION", False),  # 图片摘要（停用）
    )


app_config: AppConfig = _load_from_env()  # 全局单例配置对象

__all__ = ["AppConfig", "app_config"]  # 明确对外导出
