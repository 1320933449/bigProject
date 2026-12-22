"""错误码定义与 E1–E21 异常映射（error_codes）。

每个错误码对应 SPEC §4.1 的一行；对外 HTTP / SSE 表现由服务层按此表处理。
"""

# ===== 鉴权类 =====
AUTH_REQUIRED = "AUTH_REQUIRED"  # 缺少 token
AUTH_INVALID = "AUTH_INVALID"  # token 无效或过期
AUTH_FORBIDDEN = "AUTH_FORBIDDEN"  # 越权访问（他人 session / 无权文档 / 无权 PDF）
LOGIN_FAILED = "LOGIN_FAILED"  # 用户名或密码错误（统一文案）
LOGIN_LOCKED = "LOGIN_LOCKED"  # 连续失败后被临时锁定

# ===== 输入与会话类 =====
INPUT_INVALID = "INPUT_INVALID"  # 空问题 / 超过 1000 字 / 缺字段
SESSION_BUSY = "SESSION_BUSY"  # 同一 session 已有进行中的请求
FILE_NOT_FOUND = "FILE_NOT_FOUND"  # 文档或文件不存在（不泄露存在性）

# ===== 检索与生成类 =====
KB_EMPTY = "KB_EMPTY"  # 知识库为空（集合不存在或无 active 文档）
RETRIEVAL_UNAVAILABLE = "RETRIEVAL_UNAVAILABLE"  # Embedding / BM25 / 向量库不可用
MODEL_NO_DOCS = "MODEL_NO_DOCS"  # 识别到具体设备型号但库中无该型号现行文档（E5 兜底）
NO_EVIDENCE = "NO_EVIDENCE"  # 重排后剩余候选为 0（无依据兜底）
GEN_FAILED = "GEN_FAILED"  # 生成 LLM 重试后仍失败 / 空响应 / 内容安全拦截

# ===== 入库与文档解析类 =====
PARSE_ENCRYPTED = "PARSE_ENCRYPTED"  # PDF 加密
PARSE_CORRUPT = "PARSE_CORRUPT"  # PDF 损坏
PARSE_EMPTY = "PARSE_EMPTY"  # PDF 空文本
NOT_PDF = "NOT_PDF"  # 不是 PDF
SCANNED_PDF_UNSUPPORTED = "SCANNED_PDF_UNSUPPORTED"  # 无文字层/扫描件（本期不做 OCR）
PDF_PARSE_FAILED = "PDF_PARSE_FAILED"  # 本地 PyMuPDF 解析失败 / 超时
PAGE_MAP_MISSING = "PAGE_MAP_MISSING"  # 缺 content_list.json 或页码映射为空
MANIFEST_INVALID = "MANIFEST_INVALID"  # manifest 校验失败（E17）
INGEST_FAILED = "INGEST_FAILED"  # 入库/切换失败（E18）
INGEST_LOCKED = "INGEST_LOCKED"  # 同一 doc_id 并发导入被文件锁拒绝
INDEX_META_MISMATCH = "INDEX_META_MISMATCH"  # index_meta.json 与集合/配置不一致
EMBEDDING_UNAVAILABLE = "EMBEDDING_UNAVAILABLE"  # Embedding API / BM25 不可用（内部错误，对外转 E7）

# ===== 上传 / 审核 / 版本 / 历史版本类（v0.17 新增） =====
UPLOAD_INVALID = "UPLOAD_INVALID"  # 上传文件非 PDF / 版本号为空 / 新文档缺元数据（E20）
UPLOAD_FORBIDDEN = "UPLOAD_FORBIDDEN"  # 非上传角色或上传非本部门文档（E20）
VERSION_CONFLICT = "VERSION_CONFLICT"  # 同版本号内容不同（不覆盖，E20）
VERSION_TOO_LOW = "VERSION_TOO_LOW"  # 版本号低于当前现行版本（E20）
PENDING_EXISTS = "PENDING_EXISTS"  # 同一文档已有待审核记录（E20）
REVIEW_FORBIDDEN = "REVIEW_FORBIDDEN"  # 非本部门 DEPT_HEAD 或上传人自审（E20）
UPLOAD_NOT_FOUND = "UPLOAD_NOT_FOUND"  # 待审核记录不存在（E20）
HISTORY_FORBIDDEN = "HISTORY_FORBIDDEN"  # 无权查看历史版本 / 旧版 PDF（E21）

# ===== 错误码 → PRD 异常编号（E1–E19）映射 =====
ERROR_TO_E_CASE = {  # 每个错误码对应的 PRD §4.3 异常编号
    AUTH_REQUIRED: "E1",  # 未登录
    AUTH_INVALID: "E1",  # token 无效/过期
    AUTH_FORBIDDEN: "E19",  # 越权访问
    LOGIN_FAILED: "E2",  # 登录失败
    LOGIN_LOCKED: "E2",  # 登录锁定
    INPUT_INVALID: "E3",  # 输入非法
    SESSION_BUSY: "E13",  # 同会话并发
    FILE_NOT_FOUND: "E19",  # 文件不存在
    KB_EMPTY: "E7",  # 知识库为空
    RETRIEVAL_UNAVAILABLE: "E7",  # 检索不可用
    MODEL_NO_DOCS: "E5",  # 型号无文档
    NO_EVIDENCE: "E9",  # 无依据
    GEN_FAILED: "E10",  # 生成失败
    PARSE_ENCRYPTED: "E15",  # 加密 PDF
    PARSE_CORRUPT: "E15",  # 损坏 PDF
    PARSE_EMPTY: "E15",  # 空文本 PDF
    NOT_PDF: "E15",  # 非 PDF
    SCANNED_PDF_UNSUPPORTED: "E15",  # 扫描件/无文字层（本期不支持 OCR）
    PDF_PARSE_FAILED: "E16",  # 解析失败/超时
    PAGE_MAP_MISSING: "E16",  # 缺页码映射
    MANIFEST_INVALID: "E17",  # manifest 校验失败
    INGEST_FAILED: "E18",  # 入库失败
    INGEST_LOCKED: "E18",  # 并发导入冲突
    INDEX_META_MISMATCH: "E7",  # 索引元数据不一致（检索/入库前校验）
    EMBEDDING_UNAVAILABLE: "E7",  # Embedding 不可用
    UPLOAD_INVALID: "E20",  # 上传非法
    UPLOAD_FORBIDDEN: "E20",  # 上传无权限
    VERSION_CONFLICT: "E20",  # 同版本冲突
    VERSION_TOO_LOW: "E20",  # 版本过低
    PENDING_EXISTS: "E20",  # 待审核重复
    REVIEW_FORBIDDEN: "E20",  # 审核无权限/自审
    UPLOAD_NOT_FOUND: "E20",  # 待审核记录不存在
    HISTORY_FORBIDDEN: "E21",  # 历史版本无权
}


class KBError(Exception):  # 业务错误基类：携带错误码、中文消息与可选细节
    def __init__(self, code: str, message: str, *, detail: dict | None = None):  # 构造错误对象
        super().__init__(message)  # 交给基类 Exception 保存消息
        self.code = code  # 机器可读错误码（SPEC §4.1）
        self.message = message  # 面向用户/日志的中文说明
        self.detail = detail or {}  # 附加信息（doc_id / field / run_id 等）

    def to_dict(self) -> dict:  # 转成可放入 SSE / JSON 的字典
        return {"code": self.code, "message": self.message, "detail": self.detail}  # 三字段结构


__all__ = [name for name in dir() if name.isupper()] + ["KBError", "ERROR_TO_E_CASE"]  # 导出全部大写常量与类
