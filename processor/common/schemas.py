"""模块间共享的数据结构（schemas）。

只放数据结构（dataclass）与轻量转换函数；字段名与 SPEC §4.4 / §5 保持一致。
"""
from __future__ import annotations  # 允许类型注解中使用尚未定义的类型

from dataclasses import asdict, dataclass, field  # 数据类与字段工具
from typing import Any, Optional  # 类型注解


@dataclass
class DocMeta:  # manifest 中一条文档登记记录（对应一行 YAML）
    doc_id: str  # 逻辑文档 ID（同一文档的多个版本共用）
    title: str  # 文档标题（展示名，用于引用）
    version: str  # 版本号（同一 doc_id 内唯一）
    status: str  # 现行 / 作废
    effective_date: str  # 生效日期 YYYY-MM-DD
    supersedes: Optional[str]  # 被本版本替代的版本号（无则 None）
    equipment_model: list[str]  # 设备型号 / 适用范围（可多值）
    department: str  # 责任部门
    contact: str  # 合成联系人标识（不得填真实个人信息）
    category: str  # sop / fault / regulation
    allowed_roles: list[str]  # 允许访问的角色（必填，全员可读填 ["ALL"]）
    allowed_departments: list[str]  # 允许访问的部门（可空数组，仅按角色判定）
    file_path: str  # PDF 文件路径（相对仓库根或绝对路径）
    source: str = ""  # 来源说明（可选）
    version_label: str = ""  # 原文件上的版本写法（如 Rev.B / 第2版 / 2.0），可选
    version_source: str = ""  # 版本号来源：filename / pdf_cover / manual / derived_from_date


@dataclass
class ParsedBlock:  # 解析出的一个文本块
    block_id: int  # 块序号（从 0 开始，按文档顺序）
    page: int  # 页码（1 起；直接来自 PyMuPDF page.number + 1）
    page_idx: int  # 页索引（0 起；page == page_idx + 1）
    type: str  # title / text / table / image
    text: str  # 块的文本内容


@dataclass
class ParsedDocument:  # 单份 PDF 的解析结果
    doc_id: str  # 逻辑文档 ID
    doc_version: str  # 版本号
    source_sha256: str  # 源文件 SHA-256（缓存键组成）
    parser: str  # 解析器标识（本期固定 "pymupdf-text"）
    parsed_at: str  # 解析时间（ISO8601）
    cache_dir: str  # 缓存目录（data/parsed/<doc_id>/<version>/）
    md_path: str  # full.md 路径
    pages: int  # 总页数
    blocks: list[ParsedBlock] = field(default_factory=list)  # 全部文本块（按文档顺序）
    stats: dict[str, Any] = field(default_factory=dict)  # 统计信息（pages / block_count 等）


@dataclass
class Chunk:  # 切块后的一个片段（带全部元数据）
    chunk_key: str  # 业务键："{doc_id}:{version}:{index}"（日志用）
    index: int  # 该文档内的片段序号（从 1 连续递增）
    doc_id: str  # 逻辑文档 ID
    file_title: str  # 文档标题（引用展示名）
    doc_version: str  # 版本号
    status: str  # staging / active / archived
    effective_date: str  # 生效日期
    content: str  # 片段正文
    page: int  # 起始页（1 起）
    page_end: int  # 结束页（1 起，>= page）
    section_title: str  # 所属章节标题（最近一级标题）
    parent_title: str  # 上级标题（无则为空字符串）
    part: int  # 同章节内序号（1 起）
    equipment_model: list[str]  # 设备型号数组
    department: str  # 责任部门
    acl_roles: list[str]  # 允许访问的角色数组
    acl_departments: list[str]  # 允许访问的部门数组
    chunk_strategy: str  # structure / recursive
    source_path: str  # 原 PDF 路径
    char_count: int = 0  # 正文字符数（= len(content)）

    def __post_init__(self) -> None:  # 构造后自动补齐 char_count
        self.char_count = len(self.content)  # 便于校验与统计


@dataclass
class IndexMeta:  # 索引元数据（data/index_meta.json）
    schema_version: str  # 固定 "v2"
    vector_store: str  # tencent_vectordb / milvus
    collection: str  # 集合名（kb_chunks_v2）
    embedding_model: str  # Embedding 模型名
    embedding_dim: int  # 向量维度（1024）
    bm25_encoder: str  # BM25 编码器标识
    max_chunk_chars: int  # 切块上限
    built_at: str  # 构建时间（ISO8601）


@dataclass
class UserContext:  # 当前登录用户（每轮从 users.yaml 实时读取）
    user_id: str  # 用户唯一标识
    name: str  # 姓名
    department: str  # 部门（用于部门级 ACL）
    roles: list[str]  # 角色列表（用于角色级 ACL）


@dataclass
class Turn:  # 一条历史对话
    role: str  # user / assistant
    text: str  # 消息文本


@dataclass
class QueryUnderstanding:  # 查询理解的输出（a_node）
    rewritten_query: str  # 指代消解后的查询文本
    equipment_models: list[str]  # LLM 识别出的设备型号（原始）
    model_explicit: bool  # 用户是否明确提到了型号
    model_status: str  # none / matched / absent
    filter_models: list[str]  # 命中 manifest 的型号原值（用于过滤）
    degraded: bool = False  # 是否发生降级（改写失败回退原问题）
    history_intent: bool = False  # 是否请求历史版本（旧版/历史版本/已作废等，自动识别）


@dataclass
class RetrievalHit:  # 一条召回/重排结果
    chunk_id: Any  # 向量库主键（INT64）
    content: str  # 片段正文（完整）
    doc_id: str  # 逻辑文档 ID
    file_title: str  # 文档标题
    doc_version: str  # 版本号
    page: int  # 起始页
    page_end: int  # 结束页
    section_title: str  # 章节标题
    equipment_model: list[str]  # 设备型号数组
    source_path: str  # 原 PDF 路径
    dense_score: Optional[float] = None  # 稠密分支得分（可选）
    sparse_score: Optional[float] = None  # 稀疏分支得分（可选）
    hybrid_score: Optional[float] = None  # 路内融合得分（可选）
    rrf_score: Optional[float] = None  # 两路 RRF 得分（可选）
    rerank_score: Optional[float] = None  # RunRerank 原始分（可选）


@dataclass
class RefDoc:  # 送进 Prompt 的参考资料（引用校验用）
    ref_no: int  # 编号（从 1 起，对应 [资料N]）
    doc_id: str  # 逻辑文档 ID
    file_title: str  # 文档标题
    doc_version: str  # 版本号
    page: int  # 起始页
    page_end: int  # 结束页
    section_title: str  # 章节标题
    content: str  # 原文片段（完整）
    source_path: str  # 原 PDF 路径


@dataclass
class Citation:  # 回答中的一条有效引用
    ref_no: int  # 对应资料编号
    doc_id: str  # 文档 ID
    file_title: str  # 文档标题
    doc_version: str  # 版本号
    page: int  # 起始页
    page_end: int  # 结束页
    quote: str  # 原句摘录（最多 200 字）


@dataclass
class GateDecision:  # 证据判定结果（h_node）
    decision: str  # answer / fallback / error
    reason: str  # ok / no_evidence / model_no_docs / retrieval_error


@dataclass
class Direction:  # 兜底方向参考的一条
    kind: str  # doc_section / contact / keyword
    text: str  # 展示文本
    doc_id: Optional[str] = None  # 关联文档 ID（doc_section 时给出）


@dataclass
class FallbackOutcome:  # 兜底输出
    notice: str  # 主声明（固定“未在现行文件中找到确切依据”）
    model_notice: Optional[str]  # E5 专用话术（型号无文档时）
    directions: list[Direction]  # 方向参考列表（三类真实来源）
    stream_text: str  # 拼好的完整兜底文本（用于流式输出/FINAL）


def to_dict(obj: Any) -> Any:  # 递归把 dataclass 转成普通 dict（JSON 友好）
    if hasattr(obj, "__dataclass_fields__"):  # 是 dataclass 时
        return asdict(obj)  # 标准库转换
    return obj  # 其他类型原样返回


__all__ = [  # 明确对外导出的数据结构名
    "DocMeta", "ParsedBlock", "ParsedDocument", "Chunk", "IndexMeta", "UserContext",
    "Turn", "QueryUnderstanding", "RetrievalHit", "RefDoc", "Citation", "GateDecision",
    "Direction", "FallbackOutcome", "to_dict",
]
