"""公共枚举常量（constants）。

集中定义状态值、角色、SSE 事件名、切片策略名等，避免各模块散落字符串字面量。
"""

# ===== 文档清单（manifest）中的文档状态 =====
DOC_STATUS_CURRENT = "现行"  # manifest 中“现行版本”的取值
DOC_STATUS_RETIRED = "作废"  # manifest 中“作废版本”的取值

# ===== 向量库中 chunk 的状态 =====
CHUNK_STATUS_STAGING = "staging"  # 导入中：写入完成但未激活，检索不可见
CHUNK_STATUS_ACTIVE = "active"  # 现行：可被检索；同一 doc_id 索引中只保留现行版

# ===== 切片策略 =====
STRATEGY_STRUCTURE = "structure"  # 结构感知切片（按章节标题，默认）
STRATEGY_RECURSIVE = "recursive"  # 递归字符切片（兜底）

# ===== 角色 / 权限 =====
ROLE_ALL = "ALL"  # 公共角色：所有登录用户隐含拥有，用于全员可读文档
KNOWN_ROLES = ("ENGINEER", "OPERATOR", "FUNC", "HR", "MANAGER", ROLE_ALL)  # 示例角色集合（校验用）
ROLE_ENGINEER = "ENGINEER"  # 设备/工艺工程师
ROLE_OPERATOR = "OPERATOR"  # 一线操作员
ROLE_FUNC = "FUNC"  # 职能部门员工
ROLE_HR = "HR"  # 人力资源
ROLE_MANAGER = "MANAGER"  # 部门管理人员

# ===== 文档类别 =====
CATEGORY_SOP = "sop"  # 作业标准 / 操作手册
CATEGORY_FAULT = "fault"  # 故障排查手册
CATEGORY_REGULATION = "regulation"  # 规章制度
KNOWN_CATEGORIES = (CATEGORY_SOP, CATEGORY_FAULT, CATEGORY_REGULATION)  # 合法类别集合

# ===== 向量存储实现类型 =====
STORE_TENCENT_VECTORDB = "tencent_vectordb"  # 默认：腾讯云向量数据库
STORE_MILVUS = "milvus"  # 回退：自建 Milvus

# ===== SSE 事件名（与 SPEC §4.2 一致）=====
SSE_DELTA = "delta"  # 增量文本
SSE_FINAL = "final"  # 最终权威输出（status: answered / fallback）
SSE_ERROR = "error"  # 系统级错误（带 code/message）

# ===== 问答输出状态 =====
STATUS_ANSWERED = "answered"  # 正常回答（带有效引用）
STATUS_FALLBACK = "fallback"  # 兜底回答（未找到依据 / 引用校验失败被整段替换）
STATUS_ERROR = "error"  # 系统错误

# ===== 历史消息角色 =====
MSG_ROLE_USER = "user"  # 用户消息
MSG_ROLE_ASSISTANT = "assistant"  # 助手消息
