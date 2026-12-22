# SPEC：半导体封测企业内部知识库 RAG 问答助手 —— 技术规格与开发任务拆解

| 项 | 内容 |
|---|---|
| 版本 | v1.9（2026-12-22，同步 PRD v0.18：上传版本候选自动提取（方案 B，`/uploads/preview`、封面/文件名候选、version_label/version_source）；其余同 v1.8） |
| 依据 | [docs/PRD.md](PRD.md) v0.18（需求与验收门槛以 PRD 为准；新增上传版本候选自动提取） |
| 代码基底 | `C:\rags`（knowledge_base_1015）：LangGraph 双工作流 + FastAPI + SSE + Milvus + BGE-M3 + HyDE + RRF + Rerank + MongoDB 历史（骨架为旧技术栈，按 D3、D9–D12 改造为腾讯云托管接口） |
| 读者 | 用 Vibe Coding 实现本项目的开发者 / 编码助手、测试人员 |
| 范围 | 只定义目录结构、模块接口、数据流、任务拆解与里程碑、依赖、最小验证命令；**不含实现代码** |

> 约定：`F1–F12` 为 PRD 功能编号，`E1–E19` 为 PRD §4.3 异常编号，`T<x>.<y>` 为本 SPEC 任务编号。凡引用“PRD §x”均指 `docs/PRD.md` v0.18 对应章节。

---

## 1. 架构总览

### 1.1 组件清单

| 组件 | 形态 | 职责 | 关键依赖 |
|---|---|---|---|
| Web 单页（`web/pages/chat.html`） | 静态页 | 登录、提问、SSE 渲染、引用卡片、兜底分区、耗时面板、历史版本“已作废”样式 | 检索服务 8001 |
| 上传/审核管理页（`web/pages/admin.html`） | 静态页（登录后使用） | 文档上传（自动识别 doc_id/版本号）、本部门待审核列表、通过并发布/驳回（上传人 ≠ 审核人） | 检索服务 8001；`python-multipart` |
| 检索服务（`web/api/query_service.py`） | FastAPI，容器 `api`（CPU），端口 8001 | 登录/鉴权、会话、SSE、文件鉴权接口、上传/审核接口、承载 `KBQueryWorkflow` | 向量库（当前 Milvus，`VECTOR_STORE=milvus`；VectorDB 后期可选）、MongoDB、腾讯云 Embedding API、BM25（tcvdb-text）、知识引擎 RunRerank、混元/TokenHub LLM API |
| 查询工作流（`processor/query_processor/`） | LangGraph StateGraph | 查询理解 → 召回（A ∥ B）→ RRF → Rerank → 证据判定 → 生成 / 兜底 | 同上 |
| 离线入库 CLI（`cli/` + `processor/import_processor/`） | 命令行进程 | manifest 校验、本地 PyMuPDF 解析文本型 PDF、切块、Embedding + BM25、向量库 staging → 旧版 active 归档 archived → 新版 active | PyMuPDF、腾讯云 Embedding API、tcvdb-text、Milvus（当前）/ VectorDB（可选）、data/ |
| 本地 PDF 解析（PyMuPDF） | 本地 Python 库（非外部接口） | 抽取**文本型 PDF** 的文字层（逐页文本块 + 页码）；**无 OCR**：扫描件/无文字层 PDF 拒绝（OCR 后期迭代再上腾讯云 OCR 多模态文档解析） | `pymupdf 2.3` |
| 腾讯云 Embedding API | 托管 API（OpenAI 兼容 `POST /v1/embeddings`，`hunyuan-embedding`，1024 维；备选 TokenHub `kinfra-text-embedding-0.6b`，1024 维） | 文档 / 查询稠密向量 | `EMBEDDING_API_BASE / EMBEDDING_API_KEY / EMBEDDING_MODEL` |
| BM25 稀疏（`tcvdb-text`） | 本地工具包（无模型推理） | 文档 `encode_texts` / 查询 `encode_queries` 生成稀疏向量（中文默认词典） | `tcvdb-text` |
| Milvus 向量库（当前主用，`VECTOR_STORE=milvus`） | 腾讯云 CVM 自建容器（Milvus 3.0.x + etcd + 内置 MinIO，`deploy/milvus-compose.yml`） | 稠密 + 稀疏混合检索、标量过滤（status / ACL / 型号）；`ARRAY_CONTAINS` 前置过滤 | pymilvus 3.0.4；`MILVUS_URL` |
| 腾讯云向量数据库 VectorDB（后期可选，`VECTOR_STORE=tencent_vectordb`） | 托管实例（当前未开放） | 与 Milvus 逻辑 schema 等价；开放后切回需重建索引 | `tcvectordb 2.1.1`；控制台实例 URL / 用户名 / Key |
| 腾讯云知识引擎原子能力 RunRerank | 托管 API（`lkeap.tencentcloudapi.com`，Version 2024-05-22，地域 `ap-guangzhou` / `ap-beijing`，模型 `lke-reranker-base`） | 重排打分（原始分，可负；Query+Docs 总长 ≤ 2000 字符） | 腾讯云 SDK（lkeap）、`TENCENTCLOUD_SECRET_ID/KEY` |
| MongoDB | 容器 `mongo`（本地/单机调试）或腾讯云数据库 MongoDB 托管 | 会话（sessions）、多轮历史（chat_messages） | `MONGO_URL` |
| 生成 LLM | 腾讯云混元 OpenAI 兼容 API | 查询改写、HyDE、回答生成、评测裁判 | `OPENAI_API_BASE/API_KEY/LLM_DEFAULT_MODEL` |
| 评测（`eval/`，入口 `cli eval`） | 离线脚本 | 测试集执行、自定义指标、RAGAS、消融、阈值标定 | 检索服务/工作流、混元 LLM API、腾讯云 Embedding API |

**不部署**：`web/api/import_service.py`（8000）、`web/pages/import.html`、百炼 MCP 联网搜索、应用侧 MinIO、GPU 实例、自建 BGE / MinerU / rerank 服务、OCR 服务、COS。

### 1.2 两条链路

- **离线建库**：`manifests/docs.yaml` → 校验 → 本地 PyMuPDF 解析文本型 PDF（缓存；无 OCR）→ 切块（策略）→ 腾讯云 Embedding API（稠密 1024）+ `tcvdb-text` BM25（稀疏）→ VectorDB staging → 切换 active → 入库报告。
- **在线问答**：`chat.html` → 登录 → 会话 → `/query` → 鉴权中间件 → LangGraph（查询理解 → 召回 A∥B：Embedding + BM25 + VectorDB hybrid → RRF 20 → 知识引擎 RunRerank top5 → 证据判定 → 生成/兜底）→ SSE → 前端引用卡片 / 兜底分区；每轮写 Mongo 历史。

【此处需要一张系统架构图：浏览器、检索服务、LangGraph 工作流、腾讯云 VectorDB、MongoDB、腾讯云 Embedding / RunRerank API、混元 LLM API、本地 PyMuPDF 解析与离线 CLI 的关系】

---

## 2. 目录结构

以 `C:\rags` 分层为基底迁入本仓库根目录（不迁 `.git/`、`.idea/`、`.env`、`testFastapi/`、`testSSE/`、本地绝对路径样例），目标结构如下（标记：`[沿用]` `[改造]` `[新增]` `[停用]`）：

```text
project2/
├─ docs/
│  ├─ PRD.md                            # 需求（v0.14）
│  └─ SPEC.md                           # 本文件
├─ research/                            # 语料素材（公开 PDF + 抽取结果）[沿用]
│  ├─ sources/<slug>/*.pdf
│  └─ extract/
├─ manifests/
│  └─ docs.yaml                         # [新增] 文档登记（版本/ACL/设备型号/责任部门/联系人/分类）
├─ config/                              # [改造]
│  ├─ app_config.py                     # [新增] 运行开关与超时/阈值/窗口等全局配置
│  ├─ auth_config.py                    # [新增] AUTH_SECRET / TOKEN_TTL / 登录锁定 / ticket TTL
│  ├─ lm_config.py                      # [改造] OpenAI 兼容（腾讯云混元）
│  ├─ embedding_config.py               # [改造] 腾讯云 Embedding API（端点/模型/Key/超时，1024 维）
│  ├─ vector_store_config.py            # [新增] VECTOR_STORE / VECTORDB_URL / VECTORDB_USERNAME / VECTORDB_KEY / VECTORDB_DATABASE / VECTORDB_COLLECTION；回退 Milvus 配置
│  ├─ milvus_config.py                  # [回退] 仅 VECTOR_STORE=milvus 时使用
│  ├─ parser_config.py                  # [新增] 本地文本型 PDF 解析（PyMuPDF：超时/重试/缓存/最小字符数；无 OCR）
│  ├─ reranker_config.py                # [改造] 知识引擎 RunRerank（地域/模型/超时/阈值/截断上限）
│  ├─ retrieval_config.py               # [新增] top_k / 权重 / HyDE / 阈值 / 开关（可并入 app_config）
│  ├─ users.yaml                        # [新增] 用户表（user_id/name/department/roles/password_hash）
│  ├─ bailian_mcp_config.py             # [停用] 保留文件不引用
│  └─ minio_config.py                   # [停用] 仅图片摘要启用时需要
├─ processor/
│  ├─ common/                           # [新增] 公共契约
│  │  ├─ schemas.py                     # 数据契约（§4.4、§5）
│  │  ├─ error_codes.py                 # 错误码枚举与 E1–E19 映射（§4.1）
│  │  ├─ constants.py                   # 枚举值：status/strategy/roles/事件名
│  │  └─ vector_store/                  # [新增] 向量存储适配层（D11）
│  │     ├─ base.py                     # 统一接口：ensure_collection / insert_staging / activate_version / hybrid_search / filter 语法
│  │     ├─ tencent_vectordb_store.py   # 默认实现（腾讯云 VectorDB，tcvectordb）
│  │     └─ milvus_store.py             # 回退实现（Milvus 3.0.x，pymilvus 3.0.4）
│  ├─ import_processor/
│  │  ├─ main_graph.py                  # [改造] KBImportWorkflow（CLI 驱动）
│  │  ├─ state.py                       # [改造] ImportGraphState
│  │  ├─ base.py / exceptions.py / import_config.py   # [沿用/小改]
│  │  ├─ validators/manifest_validator.py             # [新增] E17 整批校验
│  │  ├─ parsers/base.py, pymupdf_parser.py, page_map.py  # [新增] 文本型 PDF 解析适配（PyMuPDF，无 OCR）与页码映射
│  │  ├─ chunkers/base.py, structure_chunker.py, recursive_chunker.py  # [新增]
│  │  ├─ embedding.py                   # [新增] 文档向量化编排（腾讯云 Embedding API + tcvdb-text BM25）
│  │  ├─ index_writer.py                # [新增] staging→active / 文件锁（经 VectorStore 适配层）
│  │  ├─ collection_schema.py           # [新增] 集合字段/索引/index_meta 契约（VectorDB 与回退 Milvus 逻辑等价）
│  │  ├─ report.py                      # [新增] 入库报告（含 PII 扫描结果）
│  │  ├─ nodes/ a_node_entry.py ~ g_node_import_milvus.py   # [改造/部分保留]
│  │  └─ prompt/                        # [停用] item_name_recognition（保留不引用）
│  ├─ query_processor/
│  │  ├─ main_graph.py                  # [改造] 目标图（§6.2）
│  │  ├─ state.py                       # [改造] QueryGraphState
│  │  ├─ base.py                        # [沿用]
│  │  ├─ acl_expr.py                    # [新增] 权限/状态/型号过滤表达式（按 VectorStore 语法：VectorDB 或回退 Milvus）
│  │  ├─ query_understand.py            # [新增] 多轮改写 + 设备型号识别（配 prompt/）
│  │  ├─ citation.py                    # [新增] 引用解析 + 校验
│  │  ├─ fallback.py                    # [新增] 兜底方向生成
│  │  ├─ nodes/a_node_query_understand.py（由 a_node_item_name_confirm 改造）
│  │  ├─ nodes/b_node_search_embedding.py       # [改造]
│  │  ├─ nodes/c_node_search_embedding_hyde.py  # [改造]
│  │  ├─ nodes/d_node_web_search_mcp.py         # [停用] 不接入图
│  │  ├─ nodes/e_node_rrf.py                    # [改造]
│  │  ├─ nodes/f_node_rerank.py                 # [改造]
│  │  ├─ nodes/g_node_answer_output.py          # [改造]
│  │  ├─ nodes/h_node_evidence_gate.py          # [新增]
│  │  ├─ nodes/i_node_fallback_output.py        # [新增]
│  │  └─ prompt/ answer_prompt.py [改造], search_embedding_hyde.py [沿用], item_name_confirm.py→query_understand.py [改造]
├─ utils/
│  ├─ auth_utils.py                     # [新增] 密码哈希、JWT、ticket 签发/校验
│  ├─ tencent_cloud_utils.py            # [新增] 腾讯云 SDK 客户端工厂（知识引擎 LKEAP RunRerank，统一鉴权与地域）
│  ├─ embedding_utils.py                # [改造] 腾讯云 Embedding API 客户端 + BM25Encoder（tcvdb-text）
│  ├─ llm_utils.py                      # [改造] 超时/重试参数
│  ├─ milvus_utils.py                   # [回退] 仅 VECTOR_STORE=milvus 时使用
│  ├─ reranker_http_utils.py            # [改造] 调用知识引擎 RunRerank（替换 DashScope / 自建服务）
│  ├─ mongo_history_utils.py            # [改造] (user_id, session_id) 历史 + sessions
│  ├─ sse_utils.py                      # [改造] DELTA/FINAL/ERROR
│  ├─ task_utils.py                     # [沿用/小改] 单进程任务状态
│  ├─ pii_scan.py                       # [新增] PII 正则扫描
│  └─ minio_utils.py                    # [停用]
├─ web/
│  ├─ api/query_service.py              # [改造] 8001：/login /session /query /stream /history /files /healthz /chat.html /admin.html /uploads /reviews
│  ├─ api/auth.py                       # [新增] 鉴权依赖/中间件
│  ├─ api/import_service.py             # [停用] 不部署
│  ├─ pages/chat.html                   # [改造] 登录、流式、引用卡片、兜底分区、耗时面板
│  └─ pages/admin.html                  # [新增 v1.8] 文档上传/审核管理页（按部门审核）
├─ cli/                                 # [新增]
│  ├─ __main__.py / main.py             # 子命令注册
│  ├─ doctor.py / ingest.py / check_manifest.py / inspect_index.py
│  ├─ retrieve.py / ask.py / scan_pii.py / loadtest.py / selfcheck.py
├─ eval/                                # [新增]
│  ├─ testset.jsonl                     # 70–100 题、7 类各 ≥10
│  ├─ metrics.py / ragas_adapter.py / run_eval.py / report_render.py
├─ deploy/                              # [新增]
│  ├─ Dockerfile.api                    # 单容器（CPU）；无 GPU / rerank / mineru 容器
│  ├─ docker-compose.yml                # api + 本地调试 mongo；回退 Milvus 时追加 milvus+etcd+minio
│  └─ README.md                         # 部署步骤、规格、费用估算
├─ data/                                # [新增][gitignore] 运行数据
│  ├─ raw/<doc_id>/<file>.pdf           # 原始 PDF（或由 manifest file_path 指向 research/）
│  ├─ parsed/<doc_id>/<version>/        # 本地解析产物缓存（full.md / content_list.json / meta.json）
│  ├─ index_meta.json                   # 索引元数据（vector_store / embedding_model / embedding_dim / bm25_encoder / schema / 时间）
│  ├─ ingest_reports/                   # 入库报告
│  └─ eval_reports/                     # 评测报告
├─ test/                                # [沿用/扩展] unit、integration、fixtures
├─ tool/logger.py                       # [沿用] 日志
├─ requirements.txt / requirements-dev.txt  # [新增] 依赖锁定
├─ .env.example                         # [改造] 清理密钥残留，仅占位符
├─ .gitignore                           # [改造] 追加 data/、.env、模型缓存
└─ README.md                            # [改造] 运行说明（替换 Gitee 模板）
```

---

## 3. 架构决策（ADR 摘要）

| ID | 决策 | 理由 / 备注 |
|---|---|---|
| D1 | 入库只走 CLI；HTTP 导入服务与导入页不部署 | PRD §5.1、8.3；减少鉴权面与验收面 |
| D2 | 鉴权：HS256 JWT 只带 `user_id`（`exp`、`iat`），部门/角色每次请求实时读 `users.yaml`；`session_id` 服务端生成并绑定用户；PDF 通过「短期 ticket」或 Bearer 访问 | PRD §5.3.1、5.4.1、11.8；浏览器直接打开链接无法带 Authorization 头，需 ticket（HMAC 签名，TTL 300s，绑定 user_id + doc_id） |
| D3 | **模型与外部能力走腾讯云托管接口，不本地部署模型、不租 GPU**：LLM = 混元 OpenAI 兼容端点；Embedding = 腾讯云 Embedding API（OpenAI 兼容 `POST /v1/embeddings`，`hunyuan-embedding` 1024 维；备选 TokenHub `kinfra-text-embedding-0.6b` 1024 维；旧 `GetEmbedding` 已预下线，不用）；Rerank = 知识引擎原子能力 `RunRerank`；稀疏向量 = BM25（`tcvdb-text`）；向量库 = 腾讯云 VectorDB（回退见 D11）。**文档解析不走云接口**：使用本地 PyMuPDF 抽取文本型 PDF 文字层（见 D12）；OCR 与 COS 本期不做 | PRD §5.4.4、§6.1、§11.6 |
| D4 | **chunk_id 由客户端确定性生成（关闭 auto_id）**：`chunk_id = int64(blake2b(doc_id + ":" + version + ":" + chunk_index))`（取低 63 位非负整数）；状态机 `staging → active` | 满足幂等与两阶段切换（失败可重放同一主键）；PRD v0.13 §11.4 已同步为“显式确定性 INT64 主键（关闭 auto_id）” |
| D5 | 证据判定为纯规则：过滤后剩余候选数 = 0 → 兜底；不额外调用 LLM | PRD §5.2.4；省一次调用与延迟 |
| D6 | 错误分层：系统级错误（检索/生成不可用）走 SSE `ERROR`；无依据走兜底 `FINAL(status=fallback)`；正常走 `FINAL(status=answered)` | PRD §4.3 E7/E9/E10、§4.4 |
| D7 | 查询理解输出：`rewritten_query` + `equipment_models[]` + `model_explicit`；型号与 manifest 已知型号（归一化后）匹配 → 过滤；明确提到型号但库中无 → 直接兜底 E5；未明确型号 → 不过滤 | PRD §5.2.1、E5、E4 |
| D8 | 评测：RAGAS 的裁判 LLM 走腾讯云混元 API、裁判 Embedding 走腾讯云 Embedding API（不再使用本地 BGE-M3、不走 OpenAI 默认）；RAGAS 仅在可回答题子集计算 | PRD §5.4.3、7.9、11.7 |
| D9 | 向量混合检索：每个路由内用 VectorDB `hybrid_search`（`ann` 稠密 + `match` 稀疏 + `rerank` `WeightedRerank(['vector','sparse_vector'], [0.8,0.2])`，或 `RerankRrf(rrf_k=60)`；默认 Weighted 0.8/0.2）；关闭稀疏时该路由改用纯稠密检索；两路（原查询 / HyDE）用客户端 RRF（k=60，排名从 1 起算）合并为 20 条候选 | PRD §5.2.2、6.1；`hybrid_search` 与过滤表达式语法、数组过滤（ACL/型号）在 T1.3 于真实 VectorDB 实例上验证；Milvus 3.0.x 回退实现使用 `WeightedRanker(norm_score=True)` + `ARRAY_CONTAINS` |
| D10 | Rerank 过滤规则：知识引擎 `RunRerank` 原始分（实数，可为负，越大越相关）≥ `RERANK_SCORE_THRESHOLD`（评测集原始分标定），按分数降序取前 `RERANK_TOP_N=5`；送打分的候选文本按 `RERANK_MAX_TOTAL_CHARS=2000`（Query+Docs 总长上限）截断；骨架断崖截断停用 | PRD §5.2.3、7.2；不再做 sigmoid 归一化 |
| D11 | **向量存储适配层 `VectorStore`**（`processor/common/vector_store/`）：**当前默认 `MilvusStore`**（`VECTOR_STORE=milvus`，腾讯云 CVM 自建 Milvus 3.0.x + pymilvus 3.0.4，`deploy/milvus-compose.yml`）——因腾讯云 VectorDB 当前未开放；`TencentVectorDBStore`（`tcvectordb`）实现保留，待 VectorDB 开放后可通过 `VECTOR_STORE=tencent_vectordb` 切回（`index_meta.json` 记录 `vector_store`，切换需重建索引）。两种实现逻辑集合等价（`kb_chunks_v2`）；业务代码不得绕过适配层直接调用厂商 SDK | 权限过滤必须“先过滤后召回”（红线）；实现可切换、语义不变（PRD v0.15） |
| D13 | **权限与版本流程（PRD v0.17）**：① 新增角色 `PROCESS`（工艺工程师）、`DEPT_HEAD`（部门负责人/审核人）；② 文档上传/审核：`UPLOAD_ROLES=ENGINEER,PROCESS,FUNC,HR,DEPT_HEAD` 且限本部门；审核人 = 同部门 `DEPT_HEAD` 且上传人 ≠ 审核人；上传进 `pending_review`（不写 manifest/向量库），审核通过后自动更新 manifest 并入库；③ chunk 三态 `staging/active/archived`，新版本切换只把旧版 active 置 archived（不删除）；默认检索 `status == "active"`；④ 历史查询：问题自动识别 `history_intent`，`HISTORY_VIEW_ROLES=ENGINEER,PROCESS,DEPT_HEAD,HR,MANAGER` 可查 `status == "archived"`（叠加 ACL），`OPERATOR/FUNC` 不可查走兜底 `HISTORY_FORBIDDEN`；旧版 PDF 同权限；⑤ 版本号强制非空唯一；同版本重传内容相同幂等跳过、内容不同拒绝；保留幂等写入与条件清理 | PRD §3.2、§4.3 E20/E21、§5.2.8、§5.3.3、§5.4.1、§11.8 |
| D12 | **文档解析使用本地 PyMuPDF 抽取文本型 PDF 的文字层（无 OCR、无 COS、无外部解析接口）**：逐页抽取文本块，输出 `full.md` + `content_list.json`（`block → page_idx`，页码 = PyMuPDF `page.number + 1`）+ `meta.json`，缓存到 `data/parsed/<doc_id>/<version>/`；全文字层有效字符数低于 `PARSE_MIN_TEXT_CHARS` 判定为扫描件/无文字层 → `SCANNED_PDF_UNSUPPORTED`（“暂不支持 OCR”）；**OCR（腾讯云 OCR 多模态文档解析）与扫描件支持列为后期迭代**，不在本期 | PRD §5.1.1、§8.2；不再使用 MinerU、无 GPU |

---

## 4. 公共数据契约

### 4.1 错误码与异常映射

| 错误码 | 触发场景 | 对外表现 | PRD 对应 |
|---|---|---|---|
| `AUTH_REQUIRED` / `AUTH_INVALID` | 无 token、token 无效或过期 | HTTP 401 | E1 |
| `AUTH_FORBIDDEN` | session 不属于当前用户、访问无权文档、无权 PDF | HTTP 403 | E19、F11 |
| `UPLOAD_INVALID` | 上传文件非 PDF / 版本号为空 / 新文档缺元数据 | HTTP 400 | E20 |
| `UPLOAD_FORBIDDEN` | 非上传角色或上传非本部门文档 | HTTP 403 | E20 |
| `VERSION_CONFLICT` / `VERSION_TOO_LOW` / `PENDING_EXISTS` | 同版本号内容不同（不覆盖）/ 版本低于现行版 / 同一文档已有待审核记录 | HTTP 409 | E20 |
| `REVIEW_FORBIDDEN` / `UPLOAD_NOT_FOUND` | 非本部门 DEPT_HEAD / 上传人自审 / 待审核记录不存在 | HTTP 403 / 404 | E20 |
| `HISTORY_FORBIDDEN` | `OPERATOR`/`FUNC` 请求历史版本或旧版 PDF | 问答走兜底“当前账号无权查看历史版本”；PDF 返回 403 | E21 |
| `LOGIN_FAILED` | 用户名或密码错误 | HTTP 401，统一文案 | E2 |
| `LOGIN_LOCKED` | 连续失败达上限后的锁定期 | HTTP 429 + 剩余锁定秒数 | E2 |
| `INPUT_INVALID` | 空问题、>1000 字、缺 session_id / question 字段 | HTTP 400 | E3 |
| `KB_EMPTY` | 向量库集合不存在或无 active 文档 | SSE `ERROR`：“知识库暂无可用文档” | E7 |
| `RETRIEVAL_UNAVAILABLE` | 腾讯云 Embedding API 失败、BM25 编码失败、VectorDB（或回退 Milvus）连接/查询失败 | SSE `ERROR`：“检索服务暂时不可用，请稍后重试” | E7 |
| `MODEL_NO_DOCS` | 识别到具体设备型号但无该型号现行文档（不入生成） | 兜底 `FINAL`：“知识库暂无该型号现行文档” | E5 |
| `NO_EVIDENCE` | 重排后剩余候选 = 0 / 无候选 | 兜底 `FINAL`：“未在现行文件中找到确切依据” | E9 |
| `GEN_FAILED` | 生成 LLM 重试 1 次后仍失败/内容安全拦截/空响应 | SSE `ERROR`（若已输出则 `partial_answer` 保留并标注未完成） | E10 |
| `SESSION_BUSY` | 同一 session 已有进行中请求 | HTTP 429 | E13 |
| `FILE_NOT_FOUND` | 文档不存在 | HTTP 404（与 403 文案一致，不泄露存在性） | E19 |
| `PARSE_ENCRYPTED` / `PARSE_CORRUPT` / `PARSE_EMPTY` / `NOT_PDF` / `SCANNED_PDF_UNSUPPORTED` | 入库 PDF 异常（加密/损坏/空文本/非 PDF）；或无文字层的扫描件（提示“暂不支持 OCR，OCR 后期迭代再上”） | 该文档失败，写报告，不产生 chunk | E15 |
| `PDF_PARSE_FAILED` / `PAGE_MAP_MISSING` | 本地 PyMuPDF 解析失败/超时（重试 1 次后）、无 `content_list.json` 或页码映射为空 | 该文档拒绝入库 | E16 |
| `MANIFEST_INVALID` | manifest 校验失败 | 整批不写索引，报 doc_id + field | E17 |
| `INGEST_FAILED` / `INGEST_LOCKED` | 切换失败（staging 回滚）、同一 doc 并发导入 | 旧版保持 active；报告失败原因 | E18 |
| `INDEX_META_MISMATCH` | `index_meta.json` 与集合/配置不一致（Embedding 模型、维度、BM25 encoder 或 vector_store） | 启动/查询/入库直接报错并提示重建 | PRD §6.1 |
| 软降级（不面向用户报错） | 查询改写失败/超时、HyDE 超时/失败、Rerank 超时/失败、历史读取失败、引用部分无效 | 记日志 + `timings/notes`，流程继续 | E4/E6/E8/E11/E12 |

### 4.2 SSE 事件契约

| 事件 | 负载字段 | 说明 |
|---|---|---|
| `DELTA` | `run_id`, `delta` | 增量文本（正常回答或兜底文本的首字即延迟测量点） |
| `FINAL` | `run_id`, `session_id`, `status`（`answered` / `fallback`）, `answer`, `citations[]`, `timings{}`（各节点毫秒） | 流结束；**`FINAL` 是最终权威输出**：`status=fallback` 时（含引用校验失败后的整段替换，E11）前端必须用 `FINAL.answer`（兜底文案）覆盖已渲染的 `DELTA` 内容；`citations[]` 见 §5.5 |
| `ERROR` | `run_id`, `code`, `message`, `partial_answer`（可空）, `timings{}` | 系统级错误；流关闭 |

事件顺序固定：`DELTA* → FINAL` 或 `DELTA* → ERROR`。

### 4.3 REST API（检索服务 8001）

| 方法 & 路径 | 鉴权 | 请求 | 成功响应 | 失败 |
|---|---|---|---|---|
| `POST /login` | 公开 | `{username, password}` | `{token, token_type:"bearer", expires_in, user:{user_id, name, department, roles[]}}` | `LOGIN_FAILED` 401 / `LOGIN_LOCKED` 429 |
| `GET /chat.html` | 公开 | — | 静态页 | — |
| `GET /healthz` | 公开 | — | `{status:"ok"}` | 503 |
| `POST /session` | 需登录 | `{}` | `{session_id}` | 401 |
| `POST /query` | 需登录 + session 归属 | `{session_id, question}`（`question` 1–1000 字） | 202 `{session_id, run_id}` | 400 / 403 / 429 |
| `GET /stream/{session_id}` | 需登录 + session 归属 | — | `text/event-stream`（§4.2） | 401 / 403 |
| `GET /history/{session_id}` | 需登录 + session 归属 | — | `{session_id, messages:[{role, text, citations?, created_at}]}` | 401 / 403 |
| `POST /files/{doc_id}/ticket` | 需登录 + 文档 ACL（`?version=` 为历史版本时另需历史查看权限） | — | `{url:"/files/{doc_id}?ticket=...", expires_in:300}` | 401 / 403 / 404 |
| `GET /files/{doc_id}?ticket=...` | ticket 或 Bearer + 文档 ACL；`?version=` 归档版本需历史查看权限 | — | `application/pdf` 字节流（前端 `#page=X` 定位） | 401 / 403 / 404 |
| `GET /admin.html` | 静态页 | — | 上传/审核管理页（前端登录） | 404 |
| `POST /uploads/preview` | 需登录 + 上传角色 | multipart：`file` | `{doc_id, doc_id_source, title, existing_title, version, version_label, version_source, effective_date, doc_no, message}`（自动识别候选，不写盘） | 400 / 403 |
| `POST /uploads` | 需登录 + 上传角色 + 本部门 | multipart：`file`、可选 `doc_id/version/title/category/effective_date/allowed_roles/allowed_departments/equipment_model`（文件名/封面候选自动补全；识别不到版本号须手工填） | `201 {upload_id, doc_id, version, status:"pending_review"}`（同版本同内容返回 `200 {status:"already_exists"}`） | 400 / 403 / 409 |
| `GET /reviews/pending` | 需登录 + `DEPT_HEAD` | — | `{items:[{upload_id, doc_id, title, version, current_version, department, uploaded_by, uploaded_at, file_name, sha256}]}`（仅本部门、排除本人上传） | 401 / 403 |
| `POST /reviews/{upload_id}/approve` | 需登录 + 同部门 `DEPT_HEAD` 且非上传人 | — | `{upload_id, status:"approved", doc_id, version, supersedes}` | 400 / 403 / 404 / 409 |
| `POST /reviews/{upload_id}/reject` | 同上 | `{reason}` | `{upload_id, status:"rejected", reason}` | 400 / 403 / 404 |

### 4.4 共享数据结构（`processor/common/schemas.py`）

| 结构 | 字段（类型） | 备注 |
|---|---|---|
| `DocMeta` | `doc_id: str`, `title: str`, `version: str`, `status: "现行"|"作废"`, `effective_date: str(YYYY-MM-DD)`, `supersedes: str|null`, `equipment_model: list[str]`, `department: str`, `contact: str`, `category: "sop"|"fault"|"regulation"`, `allowed_roles: list[str]`, `allowed_departments: list[str]`, `file_path: str`, `source: str`, **`version_label: str`（可选，原文件版本写法）**, **`version_source: str`（可选，filename/pdf_cover/manual）** | 与 `manifests/docs.yaml` 一行一一对应；`allowed_roles` 非空（全员可读含 `ALL`） |
| `UserContext` | `user_id: str`, `name: str`, `department: str`, `roles: list[str]` | 每轮从 `users.yaml` 现读；`ALL` 不入库、由过滤表达式恒定 OR 上；角色新增 `PROCESS`、`DEPT_HEAD` |
| `QueryUnderstanding` | `rewritten_query: str`, `equipment_models: list[str]`, `model_explicit: bool`, `model_status: none|matched|absent`, `filter_models: list[str]`, `degraded: bool`, **`history_intent: bool`（新）** | `history_intent` 由 LLM JSON 字段 + 关键词规则识别（旧版/历史版本/1.0/已作废等）；无历史权限时按 E21 兜底 |
| `UploadRecord`（新） | `upload_id, doc_id, version, title, department, category, effective_date, allowed_roles, allowed_departments, equipment_model, uploader_id, uploader_department, file_name, stored_path, sha256, status(pending_review/approved/rejected), reviewer_id, reviewed_at, reject_reason` | 存 `data/uploads/<upload_id>.json`，对应 PDF 存 `data/uploads/<upload_id>/`；审核通过后写 `data/raw/<doc_id>/<doc_id>-v<version>.pdf` 并更新 manifest |
| `QueryContext` | `run_id: str`, `user: UserContext`, `session_id: str`, `question: str`, `history: list[Turn]`（`Turn{role, text}`，最近 10 条） | 入口中间件构造 |
| `IndexMeta` | `schema_version:"v2"`, `vector_store: "tencent_vectordb"\|"milvus"`, `collection: str`, `embedding_model: str`, `embedding_dim: int(1024)`, `bm25_encoder: str`（如 `tcvdb-text-zh-default`）, `max_chunk_chars: int(500)`, `built_at: str(ISO8601)` | 存 `data/index_meta.json`；任一字段不一致报 `INDEX_META_MISMATCH` |
| `Citation` | `ref_no: int`, `doc_id: str`, `file_title: str`, `doc_version: str`, `page: int`, `page_end: int`, `quote: str` | 原句 `quote` 最长 200 字 |

约定：所有模块间只通过这些结构/字典传递（字段名即 JSON 键名）；结构化日志必须带 `run_id`（在线）/ `doc_id`+`version`（离线）。

---

## 5. RAG 五模块输入 / 输出接口

> 签名仅表示接口契约（参数名、类型、返回类型），不含实现。
>
> **编码规范（强制）**：实现代码**每一行都要加中文注释**，让读者能逐行看懂（含配置项、字段定义、SQL/过滤表达式、提示词模板等）。具体见 `CLAUDE.md`“工作方式 / 编码规范”。

### 5.1 模块一：文档解析（`processor/import_processor/parsers/`）

| 项 | 内容 |
|---|---|
| 入口 | `parse_document(doc: DocMeta, cfg: ParseConfig) -> ParsedDocument` |
| 输入 | `doc.file_path`（PDF 绝对/相对路径）；`ParseConfig{parser:"pymupdf", timeout_s=120, retry=1, cache_root="data/parsed", force=False, min_text_chars=20}` |
| 输出 | `ParsedDocument{doc_id, doc_version, source_sha256, parser="pymupdf-text", parsed_at, cache_dir, md_path, pages:int, blocks: list[ParsedBlock], stats{pages, block_count, text_blocks, table_blocks, image_blocks}}`；`ParsedBlock{block_id:int, page:int(1 起), page_idx:int(0 起), type:"title"\|"text"\|"table"\|"image", text:str}` |
| 处理流程 | ① 用 PyMuPDF 打开 PDF（校验可读、未加密）；② 逐页 `page.get_text(...)` 按阅读顺序抽取文本块（block 文本 + 页内顺序）；③ 生成 `full.md`（按页拼接）与 `content_list.json`（`[{block_id, page_idx, type, text, bbox?}]`）并写 `meta.json`；④ 若全文字层有效字符数 < `min_text_chars`（判定为扫描件/无文字层）→ 抛 `SCANNED_PDF_UNSUPPORTED`。全程本地完成，不调用任何云 API、不需要 COS |
| 缓存 | 键 = `source_sha256 + parser_version + mode`；命中即返回缓存（`force=True` 重解析）；产物含 `full.md`、`content_list.json`、`meta.json` |
| 不变量 | 每个 block 的 `page == page_idx + 1`；页码直接来自 PyMuPDF 页索引（`page.number + 1`）；block 顺序即文档顺序；`blocks` 为空视为失败；仅支持有文字层的文本型 PDF（无 OCR） |
| 错误 | `NOT_PDF`、`PARSE_ENCRYPTED`、`PARSE_CORRUPT`、`PARSE_EMPTY`、`SCANNED_PDF_UNSUPPORTED`（无文字层/扫描件，提示“暂不支持 OCR”）（E15）；`PDF_PARSE_FAILED`（重试 1 次后超时/失败）、`PAGE_MAP_MISSING`（`content_list.json` 缺失或映射为空）（E16）。抛类型化异常并携带 `doc_id`、`error_code` |
| 配置 | `PDF_PARSER=pymupdf`、`PARSE_TIMEOUT=120`、`PARSE_MAX_RETRY=1`、`PARSE_MIN_TEXT_CHARS=20`（多页文档按全文合计判断）；无 OCR / 无 COS / 无外部解析接口 |
| 对应任务 / 验收 | T2.1–T2.3；PRD 7.1 前三、四条 |

### 5.2 模块二：切块（`processor/import_processor/chunkers/`）

| 项 | 内容 |
|---|---|
| 入口 | `chunk_document(parsed: ParsedDocument, meta: DocMeta, cfg: ChunkConfig) -> list[Chunk]` |
| 输入 | `ParsedDocument`；`DocMeta`（取 `doc_id/title/version/effective_date/equipment_model/allowed_roles/allowed_departments/department/file_path`）；`ChunkConfig{strategy:"structure"\|"recursive", max_chars=500, min_chars=300, overlap=80}` |
| 输出 `Chunk` | `chunk_key: str`（`"{doc_id}:{version}:{index}"`）、`doc_id`、`file_title`、`doc_version`、`status:"staging"`、`effective_date`、`content`、`page:int`、`page_end:int`、`section_title`、`parent_title`、`part:int`（章节内序号，1 起）、`equipment_model: list[str]`、`department`、`acl_roles: list[str]`、`acl_departments: list[str]`、`chunk_strategy`、`source_path`、`char_count:int` |
| 策略规则 | **structure**（默认）：按 `type=="title"` 划分章节，不跨章节合并；单章节正文 > `max_chars` 时用递归规则切分（重叠 ≤ `overlap`）；同章节相邻片段 < `min_chars` 时向后合并，合并后 ≤ `max_chars`。**recursive**：按分隔符 `["\n\n","\n","。","！","？","；","."]` 递归切至 ≤ `max_chars`，相邻重叠 ≤ `overlap`；无分隔符超长串硬切。`page/page_end` = 片段包含的首/末 block 页码 |
| 不变量 | 所有非空 chunk 满足 `1 ≤ char_count ≤ max_chars`；元数据 13 项（+`doc_id` 等）100% 非空（数组字段中 `equipment_model`、`acl_departments` 可为空数组）；`acl_roles` 非空；不产生空 chunk；`index` 从 1 连续递增 |
| 错误 | `CHUNK_EMPTY`（无可用 block）、元数据缺失校验错误 |
| 配置 | `CHUNK_STRATEGY=structure`、`CHUNK_MAX_CHARS=500`、`CHUNK_MIN_CHARS=300`、`CHUNK_OVERLAP=80` |
| 对应任务 / 验收 | T2.4–T2.6；PRD 7.1 第五、六条 |

### 5.3 模块三：Embedding + 入库（`processor/import_processor/embedding.py`、`index_writer.py`）

**5.3.1 Embedding（`utils/embedding_utils.py`）**

| 项 | 内容 |
|---|---|
| 入口 | `embed_documents(texts: list[str]) -> EmbedBatch`；`embed_query(text: str) -> EmbedBatch` |
| 输入文本 | 文档向量化文本 = `"{file_title}\n{section_title}\n{content}"`（由 `embedding.py` 拼接）；查询文本 = 改写后问题原文 / HyDE 文本（由检索模块拼接） |
| 输出 `EmbedBatch` | `dense: list[list[float]]`（长度 1024）、`sparse: list[dict[int, float]]`（BM25 tokenId → weight） |
| 稠密向量（腾讯云 Embedding API） | OpenAI 兼容 `POST {EMBEDDING_API_BASE}/embeddings`，`Authorization: Bearer {EMBEDDING_API_KEY}`，body `{model: EMBEDDING_MODEL, input: [...]}`；默认 `EMBEDDING_MODEL=hunyuan-embedding`（1024 维）；备选 TokenHub `kinfra-text-embedding-0.6b`（1024 维，`EMBEDDING_API_BASE=https://tokenhub.tencentmaas.com/v1`）；**禁止使用已预下线的旧 `GetEmbedding` 接口**；`EMBEDDING_BATCH_SIZE=8`、`EMBEDDING_TIMEOUT=10s`，单批失败退化为逐条重试 1 次 |
| 稀疏向量（`tcvdb-text` BM25） | `BM25Encoder.default("zh")`；文档侧只用 `encode_texts`，查询侧只用 `encode_queries`（**禁止混用**）；encoder 标识写入 `index_meta.json`（`bm25_encoder="tcvdb-text-zh-default"`），更换需重建索引 |
| 不变量 | `len(dense[i]) == EMBEDDING_DIM == 1024`；batch 结果与单条一致；查询与索引的 Embedding 模型 / 维度 / BM25 encoder 一致（由 `index_meta.json` 校验） |
| 错误 | Embedding API 超时 / 限流 / 5xx / 返回空向量/长度不符 → `EMBEDDING_UNAVAILABLE`：入库侧使该文档失败；查询侧转 `RETRIEVAL_UNAVAILABLE`（E7）；BM25 编码异常同上 |

**5.3.2 入库（`index_writer.py` / `collection_schema.py` / `processor/common/vector_store/`）**

| 项 | 内容 |
|---|---|
| 入口 | `ensure_collection(cfg) -> None`；`insert_staging(chunks, vectors) -> StagingResult{inserted:int, chunk_ids:list[int]}`；`activate_version(doc_id, version) -> ActivateResult{deleted_old:int, activated:int}`；`cleanup_staging(doc_id, version)`；`inspect(doc_id: str|null) -> IndexStat` |
| 集合 | `kb_chunks_v2`（默认存在腾讯云 VectorDB；回退 Milvus 同逻辑 schema，见 D11）：`chunk_id` 为显式 INT64 主键（D4），字段 `content, dense_vector(1024 维，COSINE), sparse_vector(稀疏向量), doc_id, file_title, doc_version, status, effective_date, page, page_end, section_title, parent_title, part, equipment_model(数组), department, acl_roles(数组), acl_departments(数组), chunk_strategy, source_path`；对过滤用标量字段建索引（`doc_id / doc_version / status` 及数组字段，以 VectorDB 支持为准） |
| 切换算法 | ① `ensure_collection` + 校验 `index_meta.json`（缺失则首建写入，不一致报 `INDEX_META_MISMATCH`）→ ② 新版全部 chunk 以 `status="staging"` 写入 → ③ 校验写入条数 = chunk 数 → ④ 删除同 `doc_id` 且 `doc_version != 新版` 的旧记录（含 active 与残留 staging）→ ⑤ 用同一 `chunk_id` upsert 为 `status="active"` → ⑥ 返回 `ActivateResult`。②–④ 任一步失败：旧版 active 不动，残留 staging 不可被检索，重跑幂等清理 |
| 并发 / 幂等 | 同一 `doc_id` 导入持有文件锁（`data/.locks/<doc_id>.lock`）；锁冲突报 `INGEST_LOCKED`；重复导入结果一致（主键确定） |
| `IndexStat` | `{doc_id, versions:[{version, status, chunks}], active_chunks:int, total_chunks:int}` |
| 错误 | `INDEX_META_MISMATCH`、`INGEST_FAILED`、`INGEST_LOCKED`（E18） |
| 对应任务 / 验收 | T1.3、T2.7–T2.10；PRD 7.1 第七–十条、11.2 g |

### 5.4 模块四：检索 + 拼 Prompt（`processor/query_processor/`：`query_understand.py`、`acl_expr.py`、节点 b/c/e/f/h、`prompt/`）

**5.4.1 查询理解**

| 项 | 内容 |
|---|---|
| 入口 | `understand_query(question: str, history: list[Turn], known_models: set[str], cfg) -> QueryUnderstanding` |
| 输入 | `question`（≤1000 字）、`history`（最近 10 条，仅用于指代）、`known_models`（启动时由 manifest 现读的 `equipment_model` 并集，归一化：小写、去空白、全角转半角） |
| 输出 `QueryUnderstanding` | `{rewritten_query: str, equipment_models: list[str], model_explicit: bool, model_status: "none"\|"matched"\|"absent", filter_models: list[str], degraded: bool}` |
| 规则 | LLM 返回 JSON `{rewritten_query, equipment_models, model_explicit}`；失败/超时（`REWRITE_TIMEOUT=1.5s`）/非法 JSON → `rewritten_query=question`, `model_status="none"`, `degraded=true`（E4）；`model_explicit=true` 且无一条归一化命中 `known_models` → `model_status="absent"`（不进入检索，直接兜底 E5）；命中 → `filter_models` 为命中的 manifest 原值 |
| 对应任务 | T4.2；PRD 5.2.1 |

**5.4.2 检索与重排**

| 项 | 内容 |
|---|---|
| 入口 | `build_filter_expr(user, models: list[str], store_kind: str) -> str`；`retrieve(qu: QueryUnderstanding, user: UserContext, cfg) -> RetrievalResult`；`rerank(query: str, pool: list[RetrievalHit], cfg) -> RerankResult` |
| 过滤表达式 | **语义**：`status = <"active" 默认 | "archived" 仅历史查询>` AND（`acl_roles` 包含 `ALL` OR 当前用户任一角色 OR `acl_departments` 包含当前用户部门）AND（可选：`equipment_model` 包含任一命中型号）；历史查询需 `history_intent=true` 且用户角色 ∈ `HISTORY_VIEW_ROLES`（`ENGINEER/PROCESS/DEPT_HEAD/HR/MANAGER`），否则 `HISTORY_FORBIDDEN` 兜底；权限条件与型号条件各自 OR 展开，字符串值做转义。**语法由 `store_kind` 决定**：默认 `tencent_vectordb` 用 VectorDB 过滤表达式语法；回退 `milvus` 用 `status == "active" and (ARRAY_CONTAINS(acl_roles, "ALL") or ...)`。T1.3 必须先验证 VectorDB 的数组包含过滤与“先过滤后召回”；不通过则按 D11 切 `VECTOR_STORE=milvus`，不得用“检索后再过滤” |
| 单路检索 | 路 A：`embed_query(rewritten_query)` 取稠密 1024 + `BM25Encoder.encode_queries(rewritten_query)` 取稀疏；路 B（若 `ENABLE_HYDE`）：LLM 生成假设性文档（`HYDE_TIMEOUT=4.0s`）→ 对 `rewritten_query + "\n" + hyde_doc` 做同样 Embedding + BM25；每路经 `VectorStore.hybrid_search(dense, sparse, filter_expr, top_k_dense=20, top_k_sparse=20, rerank=WeightedRerank(['vector','sparse_vector'], HYBRID_WEIGHTS))`（默认 0.8/0.2；可用 `RerankRrf(rrf_k=60)` 替代）；`ENABLE_SPARSE=false` 时该路改用纯稠密检索 top_k=20 |
| 融合 | 路 A、路 B 结果（统一为 `RetrievalHit`）→ RRF（`k=60`，rank 从 1 起算，两路等权）→ 去重 → 取 20 条 `rrf_pool` |
| 输出 `RetrievalHit` | `{chunk_id, content, doc_id, file_title, doc_version, page, page_end, section_title, equipment_model, source_path, dense_score?, sparse_score?, hybrid_score?, rrf_score?, rerank_score?}` |
| `RetrievalResult` | `{route_a: list[RetrievalHit], route_b: list[RetrievalHit], rrf_pool: list[RetrievalHit]（≤20）, degraded_flags: list[str]（HYDE_DEGRADED / SPARSE_OFF / …）, filter_expr}` |
| Rerank 请求 / 响应 | 调用**腾讯云知识引擎原子能力 `RunRerank`**（`lkeap.tencentcloudapi.com`，Version `2024-05-22`，地域 `ap-guangzhou` 或 `ap-beijing`，`Model="lke-reranker-base"`）：请求 `{Query: rewritten_query, Docs: [截断文本 × n]}`（n ≤ 60）；**Query + Docs 总长 ≤ `RERANK_MAX_TOTAL_CHARS=2000` 字符**：`per_doc_budget = (2000 - len(query)) // n`（n = min(len(pool), 20)），若 `per_doc_budget < 60` 则从池尾移除候选直到 ≥ 60；截断文本 = `section_title + "\n" + content[:per_doc_budget]`；响应 `ScoreList: list[float]`（**原始分，可为负，越大越相关**，与 Docs 顺序对应）；超时 `RERANK_TIMEOUT=1.5s` |
| `RerankResult` | `{kept: list[RetrievalHit]（rerank_score ≥ RERANK_SCORE_THRESHOLD（原始分标定），按分数降序取前 RERANK_TOP_N=5）, degraded: bool}`；异常 / 超时 / 返回长度不符 → `degraded=true`，改为 `rrf_pool` 前 5（无 rerank_score）（E8）；截断只用于打分，生成与引用仍使用完整 `content` |
| 错误 | 腾讯云 Embedding API / BM25 编码 / VectorDB（回退 Milvus）不可用、集合不存在 → 抛 `RETRIEVAL_UNAVAILABLE` / `KB_EMPTY`（E7）；HyDE 失败仅降级 |
| 对应任务 / 验收 | T4.3–T4.7；PRD 5.2.2、5.2.3、7.2 |

**5.4.3 证据判定与拼 Prompt**

| 项 | 内容 |
|---|---|
| 入口 | `gate(qu, kept, degraded_flags) -> GateDecision`；`build_prompt(qu, kept, history: list[Turn]) -> PromptBundle` |
| `GateDecision` | `{decision:"answer"\|"fallback"\|"error", reason: "ok"\|"no_evidence"\|"model_no_docs"\|"retrieval_error"}`：`model_status=="absent"` → fallback/model_no_docs；检索抛错 → error；`len(kept)==0` → fallback/no_evidence；否则 answer/ok（不调用 LLM） |
| `PromptBundle` | `{prompt: str, refs: list[RefDoc]}`；`RefDoc{ref_no, doc_id, file_title, doc_version, page, page_end, section_title, content, source_path}`（`ref_no` 从 1 起，与上下文块编号一致）；上下文块格式：`[资料N] 文档名 | 版本 | 第X页（或 第X–Y页） | 章节\n<原文>` |
| Prompt 规则 | 角色与硬约束：只依据【参考资料】作答；原文优先（摘录/最小改写，不改数值、条件、顺序、警示）；每条结论必须紧跟引用 `[文档名 版本 · 第X页]`（跨页 `第X–Y页`）；资料不足必须明确写“未在现行文件中找到确切依据”且不得给操作规程；【历史对话】仅用于理解指代，明确声明“不作为事实依据”；上下文预算与 PRD 默认一致（600 字 × ≤5 段，`MAX_CONTEXT_CHARS` 可配） |
| 对应任务 / 验收 | T4.7–T4.8；PRD 5.2.4、5.2.5 |

### 5.5 模块五：LLM 生成 + 引用（`g_node_answer_output.py`、`i_node_fallback_output.py`、`citation.py`、`fallback.py`）

| 项 | 内容 |
|---|---|
| 入口 | `generate(prompt_bundle: PromptBundle, emit: Callable[[StreamEvent], None], cfg) -> GenerationOutcome`；`verify_citations(answer: str, refs: list[RefDoc]) -> CitationCheck`；`build_fallback(reason, ctx, rrf_pool, manifest_index, cfg) -> FallbackOutcome` |
| 生成输入 | `PromptBundle` + 流式回调 `emit(DELTA/FINAL/ERROR)`；LLM：`OPENAI_API_BASE/API_KEY/LLM_DEFAULT_MODEL`，`temperature ≤ 0.2`，流式 |
| `GenerationOutcome` | `{raw_answer, final_answer, citations: list[Citation], removed_invalid: int, status:"answered"\|"replaced_by_fallback"\|"failed", attempts:int, usage?, timings{}}` |
| 引用格式语法 | `[<file_title> <doc_version> · 第<X>页]` 或 `[<file_title> <doc_version> · 第<X>–<Y>页]`；`X ≥ 1`、`Y ≥ X`；`file_title`/`doc_version` 不含 `]`、换行 |
| 引用校验 `verify_citations` | 解析所有标签；逐个比对 `refs`：`file_title`、`doc_version` 完全相等，且 `(X, Y)` 落在 `[page, page_end]` 区间内 → 有效；否则移除该标签（保留其前文结论文字，记 `removed_invalid`）；返回 `{final_answer, citations（按首次出现顺序去重，quote 取该页/段落原文前 200 字）, removed_invalid}` |
| 生成规则 | 首包前失败重试 1 次；仍失败 → `status="failed"`，已输出则 `ERROR(partial_answer)`（E10）；生成成功后：若 `citations` 为空（可回答题）→ 丢弃生成文本，改走 `build_fallback(reason="no_evidence")`（E11）；否则 `FINAL(status="answered", citations)`。流式场景下已发出的 `DELTA` 不撤回：E11 触发时以 `FINAL(status="fallback", answer=兜底文案, citations=[])` 下发，前端按 §4.2 用 `FINAL.answer` 覆盖已渲染内容 |
| 兜底输出 `FallbackOutcome` | `{notice:"未在现行文件中找到确切依据", model_notice?（E5 专用话术）, directions: list[Direction], stream_text}`；`Direction{kind:"doc_section"\|"contact"\|"keyword", text, doc_id?}`；来源限制：`doc_section` 仅取 `rrf_pool` 中权限过滤后的文档/章节；`contact` 仅取这些可访问文档在 manifest 中的 `department/contact`；`keyword` 取候选章节标题词或问题关键词；固定尾部“以上仅为方向参考，非结论”；`FINAL(status="fallback", citations=[])`；不调用生成 LLM |
| 错误 / 流 | `GEN_FAILED` → `ERROR`；兜底无错误路径（`ERROR` 仅在检索/生成系统异常时出现）；`timings` 含各节点毫秒 |
| 对应任务 / 验收 | T4.9–T4.11；PRD 5.2.5、5.2.6、7.3 |

**各节点在 LangGraph State 中的读写（`QueryGraphState` 扩展字段）**

| 字段 | 写入节点 | 读取节点 |
|---|---|---|
| `run_id`, `user`, `session_id`, `question`, `history` | 入口/中间件 | 全部 |
| `rewritten_query`, `qu`（QueryUnderstanding） | a | b/c/e/f/g/h/i |
| `route_a_hits`, `route_b_hits`, `degraded_flags` | b / c | e |
| `rrf_pool` | e | f、i |
| `reranked_docs`, `rerank_degraded` | f | h、g、i |
| `decision`, `gate_reason` | h | g、i |
| `prompt_bundle` | g（内部） | g |
| `citations`, `answer`, `generation_status` | g / i | 服务层（FINAL 事件、写历史） |
| `error_code`, `error_message`, `partial_answer` | 任一节点 | 服务层（ERROR 事件） |
| `timings` | 每个节点追加 | 服务层（FINAL/ERROR） |

---

## 6. 离线建库链路与在线问答链路的数据流

### 6.1 离线建库链路（CLI）

```mermaid
flowchart LR
  A["manifests/docs.yaml + config/users.yaml"] --> B["manifest_validator（E17 整批校验）"]
  B -->|失败| X1["报 doc_id + field，不写索引"]
  B -->|通过| C["逐份文档处理"]
  C --> D["本地 PyMuPDF 解析文本型 PDF（缓存 data/parsed/doc/version；无 OCR）"]
  D -->|E15/E16| X2["记失败清单，继续下一份"]
  D --> E["Chunker（structure / recursive）"]
  E --> F["腾讯云 Embedding API（稠密 1024）+ tcvdb-text BM25（稀疏）"]
  F --> G["VectorStore.ensure_collection + index_meta"]
  G --> H["insert staging（VectorDB / 回退 Milvus）"]
  H -->|成功| I["删同 doc_id 旧 chunk + upsert 为 active"]
  H -->|失败| X3["旧版不动，残留 staging 不可检索"]
  I --> J["IngestReport（含 PII 扫描结果）"]
```

| 步骤 | 组件 | 输入 | 输出 | 失败分支 |
|---|---|---|---|---|
| 1 | `check_manifest` | `docs.yaml`、`users.yaml` | 校验通过清单 | E17 整批拒绝 |
| 2 | `parse_document` | `DocMeta`（本地文本型 PDF 路径；PyMuPDF 抽取，无 OCR） | `ParsedDocument`（blocks 带 page） | E15/E16 该文档失败（含无文字层扫描件拒绝） |
| 3 | `chunk_document` | `ParsedDocument` + `DocMeta` | `list[Chunk]`（status=staging） | 空结果/元数据错误 |
| 4 | `embed_documents` | chunk 文本列表 | dense（腾讯云 Embedding API）+ sparse（BM25） | API/编码异常 → 该文档失败 |
| 5 | `ensure_collection` | `IndexMeta` | VectorStore 集合就绪 | `INDEX_META_MISMATCH` |
| 6 | `insert_staging` → `activate_version` | chunks + vectors | 索引只保留新版 active | E18：旧版保持 active，重跑幂等 |
| 7 | `report` | 全程统计 | `data/ingest_reports/<run>.json` | 失败清单含 error_code |

### 6.2 在线问答链路

```mermaid
flowchart TD
  U["chat.html"] -->|"POST /login"| L["签发 JWT"]
  U -->|"POST /session"| S["服务端生成 session_id，绑定 user_id"]
  U -->|"POST /query"| M["鉴权中间件：JWT + 实时角色 + session 归属；E3 / E13"]
  M --> G0["LangGraph 启动（run_id）"]
  G0 --> A["a_node 查询理解：多轮改写 + 型号识别（E4）"]
  A -->|"model_status=absent（E5）"| I["i_node 兜底输出"]
  A --> B["b_node 路A：腾讯云 Embedding + BM25 → VectorDB hybrid（status+ACL+型号过滤；E7）"]
  A --> C["c_node 路B HyDE（超时 4.0s；E6）"]
  B --> E["e_node RRF k=60（候选池 20）"]
  C --> E
  E --> F["f_node 知识引擎 RunRerank（截断≤2000字；原始分阈值 top5；E8）"]
  F --> H{"h_node 证据判定"}
  H -->|"kept ≥ 1"| G["g_node 流式生成 + 引用校验（E10/E11）"]
  H -->|"kept = 0（E9）"| I
  G -->|"无有效引用（E11）"| I
  G --> SSE["SSE：DELTA* → FINAL answered"]
  I --> SSE2["SSE：DELTA* → FINAL fallback"]
  G -.->|"历史写入"| DB[("MongoDB")]
  I -.-> DB
  SSE --> U
  SSE2 --> U
```

| 步骤 | 组件 | 输入 | 输出 | 失败 / 降级 |
|---|---|---|---|---|
| 1 | 中间件 | `Authorization`、`session_id`、`question` | `QueryContext`（`run_id`、`user`、`history`、`question`） | 401/403/400/429；Mongo 不可用 → `history=[]`（E12 记日志） |
| 2 | a_node | `QueryContext` + `known_models` | `QueryUnderstanding` | 写出空/超时 → 原问题继续（E4）；`absent` → 兜底（E5） |
| 3 | b/c_node（并行） | `rewritten_query` / HyDE 文本 + `filter_expr` | 两路命中列表（VectorStore.hybrid_search） | HyDE 超时 → 空列表（E6）；腾讯云 Embedding/BM25/VectorDB → `ERROR`（E7） |
| 4 | e_node | 两路命中 | `rrf_pool`（≤20） | RRF 无外部依赖 |
| 5 | f_node | `rrf_pool` + `rewritten_query`（候选文本截断 ≤2000 字） | `reranked_docs`（top 5，过原始分阈值） | 超时/异常/返回不符 → RRF 前 5（E8） |
| 6 | h_node | `reranked_docs`、`model_status` | `decision` | 纯规则 |
| 7 | g_node / i_node | `PromptBundle` 或兜底数据 | SSE `DELTA* → FINAL`；Mongo 历史写入 | LLM 首包前重试 1 次后 `ERROR`（E10）；无有效引用 → 兜底（E11） |
| 8 | `/files/{doc_id}` | ticket 或 Bearer | PDF 流 | 401/403/404（E19） |

**历史写入**：每轮用户问题（`/query` 接收时）与最终回答（`answered` 或 `fallback`）各写一条 `chat_messages{user_id, session_id, role, text, citations[], rewritten_query?, created_at}`；`ERROR` 不写 assistant 消息。

---

## 7. 开发任务拆解与里程碑排期

### 7.0 里程碑总览与顺序

推荐顺序：**M0 → M1 → M2 → M3 → M4 → M5 → M6 → M7**（M3 可在 M2 后半段并行；M5 可与 M6 并行）。

| 里程碑 | 目标 | 依赖 | 退出标准 |
|---|---|---|---|
| **M0** 骨架清理与安全债 | 可安装、可配置、无历史包袱、无密钥 | — | `python -m cli doctor --config-only` 通过；无 dashscope/agents/minio 依赖；`C:\rags` 分层迁入 |
| **M1** VectorDB 集合 + manifest + 语料 | 让“装什么、谁能看、哪个版本现行”可校验 | M0 | manifest 正反例校验通过；腾讯云 VectorDB 集合 `kb_chunks_v2` 建表成功（T1.3 完成数组 ACL 过滤验证；不通过则启用回退 MilvusStore）；**中文文本型语料 12 份（SYN-001…SYN-009，9 个 doc_id）**，满足 PRD 7.1 门槛（≥12 份文本型 PDF）；PII 0 命中；5 个测试账号可用 |
| **M2** 解析、切片与入库（F1、F2、Embedding+入库） | 跑通离线建库全链路 | M1 | PRD 7.1 的自动化条目全部（页码映射与回答抽检记录在 M6 T6.7 执行归档）；全库每个 doc_id 只保留现行版 active；重复导入幂等 |
| **M3** 权限与登录（F11 基础、E1/E2/E19） | 身份、会话、ACL 表达式、受保护路由 | M1、M0 | 7.5 前两条 + E1/E2/E19 自动化通过 |
| **M4** 查询链路改造（F3–F6、F8、F12 服务侧） | 在线问答工作流 | M2、M3 | 7.2/7.3 功能条目、7.4 工作流与多轮条目通过；E3–E14 集成测试通过 |
| **M5** 前端引用卡片（F7） | 单页界面可用 | M4 | 7.4 界面条目 + 150 次/天、2 并发压测无崩溃无串答案 |
| **M6** 评测与消融（F9） | 用数据证明并调优 | M2、M3、M4（M5 可选） | 7.6 全部 + 7.9 DoD 达标（延迟以 M7 云上复测为准） |
| **M7** 腾讯云部署（F10） | 云上可复现、云上实测 | M2–M6 | 7.7 全部 + 7.9 云上实测达标 + E1–E19 云上冒烟 |

```text
M0 ──▶ M1 ──▶ M2 ──▶ M4 ──▶ M6 ──▶ M7
        └────▶ M3 ──▶ M4 ──▶ M5 ──▶ M6
```

### 7.1 M0 骨架清理与安全债

| ID | 任务 | 对应 PRD | 依赖 | 产出物 | 验收 |
|---|---|---|---|---|---|
| T0.1 | 处置泄露密钥、清理 `.env.example` 注释残留，确认 `.env` 未跟踪 | §11.7 | — | 轮换说明、清理后的 `.env.example`、更新 `.gitignore`（`data/`、`.env`、模型缓存） | 示例文件无任何密钥；仓库无真实密钥 |
| T0.2 | 迁入骨架（保留分层，剔除 `.git/.idea/.env/testFastapi/testSSE` 与本地绝对路径数据） | §6.1、§11.1 | — | 根目录 `config/ processor/ utils/ web/ tool/ test/` | 依赖安装后 `import processor.query_processor.main_graph` 成功 |
| T0.3 | 依赖锁定与清理（按 PRD v0.14 方案重写：全腾讯云接口 + 本期无 OCR/COS） | §6.1、§11.7 | T0.2 | `requirements.txt`、`requirements-dev.txt`（见 §8） | 从 requirements 移除本地推理栈 `torch / FlagEmbedding / transformers / accelerate / sentence-transformers / sentencepiece / modelscope`、`mineru` 与 `pillow`；加入待装项 `tencentcloud-sdk-python`（lkeap）、`tcvectordb`、`tcvdb-text`；已装项版本与 §8.1 逐条一致；无 `dashscope`、`agents`、`minio`、`cos-python-sdk-v5` |
| T0.4 | 停用清单落地（MCP 搜索、图片摘要、导入服务、商品名逻辑、本地 BGE/MinerU 推理） | §5、§11.2/§11.3 | T0.2 | 开关默认值；`import_service` 不启动；`d_node` 不入图；BGE/MinerU 代码仅保留为停用遗留 | 启动检索服务不加载百炼/DashScope；不加载任何本地模型权重；代码不再引用被停用模块 |
| T0.5 | 配置层重构与统一（`app/auth/embedding/vector_store/parser/reranker` 配置；腾讯云凭证 `TENCENTCLOUD_SECRET_ID/KEY/REGION`、VectorDB、`EMBEDDING_MODEL=hunyuan-embedding`、`EMBEDDING_DIM=1024`、`PDF_PARSER=pymupdf`） | §6.1、§11.5 | T0.2 | `config/*.py` 改造/新增 | 所有 PRD §11.5 配置键可由 `.env` 覆盖；无 1536 / text-embedding-v4 / `BGE_*` / `MINERU_*` / `RERANK_BASE_URL` / `OCR_*` / `COS_*` 残留 |
| T0.6 | 公共契约：`processor/common/{schemas,error_codes,constants}.py` | §4.1、§4.4、§11.4 | T0.2 | 数据类型、错误码、枚举常量 | 单测：schema 校验/序列化、错误码覆盖 E1–E19 |
| T0.7 | CLI 骨架 `cli/__main__.py`、`cli/main.py`（子命令注册） | §11.5 | T0.5 | 子命令：`doctor/check-manifest/ingest/inspect-index/retrieve/ask/eval/selfcheck/scan-pii/loadtest` | `python -m cli --help` 列出全部子命令；未实现子命令明确提示 |
| T0.8 | `cli doctor`（配置 + 服务连通性，脱敏输出） | §11.5 | T0.5、T0.7 | `cli/doctor.py` | `--config-only` 缺项非 0 退出并指出键名；全量模式逐项标注 up/down |
| T0.9 | 日志与 `run_id` 追踪基础（节点耗时记录工具） | §6.5 | T0.6 | `tool/logger.py` 复用 + 计时装饰 | 任一节点日志含 `run_id`/`doc_id` 与毫秒耗时 |

### 7.2 M1 VectorDB 集合 + manifest + 语料

| ID | 任务 | 对应 PRD | 依赖 | 产出物 | 验收 |
|---|---|---|---|---|---|
| T1.1 | manifest 校验器（E17 全量规则） | §5.1.3、E17 | T0.6、T0.7 | `validators/manifest_validator.py`、`cli/check-manifest` | 正例通过；反例（缺 ACL、同 doc_id 多现行、supersedes 无效、角色不在 users.yaml、日期格式错、version 重复）逐条报 `doc_id+field` 并退出非 0 |
| T1.2 | `config/users.yaml` + 密码哈希 | §5.1.3、§11.8 | T1.1 并行 | 5 个测试账号（`u_eng/u_op/u_func/u_hr/u_mgr`，角色 ENGINEER/OPERATOR/FUNC/HR/MANAGER，部门见 §9.0）；`utils/auth_utils.py` 哈希/校验 | 仅存哈希；验证通过/错误密码拒绝 |
| T1.3 | **VectorStore 适配层 + 腾讯云 VectorDB 集合 schema、索引、`index_meta.json`（含回退判定）** | §11.4、D4、D9、D11 | T0.5、T0.7 | `processor/common/vector_store/{base,tencent_vectordb_store,milvus_store}.py`、`collection_schema.py`、`index_writer.ensure_collection`、`cli inspect-index --init` | ① 在真实腾讯云 VectorDB 实例上验证：建集合、写入/upsert/按过滤删除、`hybrid_search`（ann 稠密 + match 稀疏 + WeightedRerank 0.8/0.2）、**标量过滤（`status` 等值 + `acl_roles`/`acl_departments`/`equipment_model` 数组包含）且先过滤后召回**；② 数组包含过滤或 hybrid 参数不满足 → 记录决策并启用 `VECTOR_STORE=milvus` 回退，在 Milvus 3.0.x + pymilvus 3.0.4 完成同套验收；③ 字段/索引与 §5.3.2 一致；重复初始化幂等；`index_meta` 不一致报 `INDEX_META_MISMATCH`（含 `vector_store / embedding_model / embedding_dim / bm25_encoder`） |
| T1.4 | 公开中文 OCR 文档留档（2 份，`PUB-001…002`，**本批不入库**） | 附录 B | T0.2 | `research/sources/` 保留原件 + 说明记录：`PUB-001` 公开员工手册范本（492 页）、`PUB-002` 广东省生态环境厅电子加速器作业指导书附件（300 页）实测无中文文字层（`pdftotext` 提取中文 0 字符）→ OCR 后期迭代再启用 | `manifests/docs.yaml` 不包含 `PUB-*` 条目；本批语料仅含文本型中文 PDF |
| T1.5 | 合成中文语料 12 份（9 个 doc_id，`SYN-001…SYN-009`，**全部为文本型 PDF**） | 附录 B、7.1 | T1.4 | `SYN-001` 贴片机 SOP（v1.0+v2.0 版本对，v2.0 含“贴片机 E01 报警处理”）、`SYN-002` 焊线机 SOP（v1.0+v2.0 版本对）、`SYN-003`《薪酬管理制度》（`allowed_roles:[HR, MANAGER]`）、`SYN-004` 塑封机 SOP（v1.0+v2.0 版本对，v2.0 的流程图以文字步骤描述）、`SYN-005` 测试设备故障排查手册（文本型，表格文本化）、`SYN-006` 洁净车间/ESD 管理制度（文本型）、`SYN-007` 设备点检与校准作业指导书（文本型，流程用文字步骤列出）、`SYN-008`《设备故障报修与升级流程》、`SYN-009`《培训与上岗资质管理制度》；≥2 个无答案话题 | 12 份全部可用 PyMuPDF / `pdftotext` 提取中文文字层（字符数明显高于阈值）；≥3 组版本对内容有实质差异；1 份受限文档；无扫描件/纯图片 PDF；全为简体中文 |
| T1.6 | PII 扫描工具 | §5.1.3、7.5 | T0.7 | `utils/pii_scan.py`、`cli scan-pii` | 测试语料 0 命中；含手机号样例可命中并报告 |
| T1.7 | manifest 全量登记 + 演练 | §4.1、E17 | T1.4、T1.5 | `manifests/docs.yaml` | `cli check-manifest --strict` 退出 0；受限文档 ACL 仅 `HR/MANAGER` |

### 7.3 M2 解析、切片与入库

| ID | 任务 | 对应 PRD | 依赖 | 产出物 | 验收 |
|---|---|---|---|---|---|
| T2.1 | Parser 抽象 + 本地 PyMuPDF 文本型 PDF 解析适配（b_node 改造） | F1、§11.2、D12 | T1.7 | `parsers/base.py`、`pymupdf_parser.py`、`cli ingest --parse-only` | 逐页抽取文本块 → 输出 `full.md` + `content_list.json`（block→`page_idx`）+ `meta.json`；二次运行命中缓存；超时 120s 重试 1 次；无 OCR / 无 COS / 不调用外部解析接口 |
| T2.2 | 页码映射与 block 解析 | F1、§11.2 | T2.1 | `parsers/page_map.py` | 每 block 有 `page == page_idx+1`（页码来自 PyMuPDF 页索引）；映射为空 → `PAGE_MAP_MISSING`；抽检 20 处 100% |
| T2.3 | 失败 PDF 处置（加密/损坏/空文本/非 PDF/无文字层扫描件） | E15/E16 | T2.1 | 错误分类映射（`SCANNED_PDF_UNSUPPORTED`、`PARSE_*`、`PDF_PARSE_FAILED`） | 坏样本各返回对应错误码、无 chunk、其他文档不受影响；扫描件提示“暂不支持 OCR” |
| T2.4 | Chunker 抽象 + 结构感知策略 | F2、§5.1.2 | T2.2 | `chunkers/structure_chunker.py` | 不跨章节；>500 递归；同章节短块合并 ≥300 且 ≤500；`page/page_end` 正确 |
| T2.5 | 递归策略 | F2 | T2.4 | `chunkers/recursive_chunker.py` | 分隔符顺序、≤500、重叠 ≤80；无分隔符长串硬切 |
| T2.6 | chunk 元数据装配与校验 | F2、7.1 | T2.4、T1.1 | 元数据构造器 | 100% chunk 带齐字段；`status=staging`；`acl_roles` 非空 |
| T2.7 | Embedder 适配（腾讯云 Embedding API + BM25） | F3、§6.1、D3 | T0.5 | `utils/embedding_utils.py` 改造、`import_processor/embedding.py` | 稠密 1024（OpenAI 兼容 `/v1/embeddings`，`hunyuan-embedding` 或 TokenHub `kinfra-text-embedding-0.6b`，禁旧 GetEmbedding）；稀疏 = `tcvdb-text` `BM25Encoder.default("zh")`（文档 `encode_texts` / 查询 `encode_queries` 不混用）；文档文本 = 标题+章节+正文；batch/超时可配；外部 API 异常转类型化错误；模型与 encoder 写入 `index_meta.json` |
| T2.8 | Indexer：staging → active + 文件锁（经 VectorStore 适配层） | F2、§11.2 g、E18、D11 | T1.3、T2.6、T2.7 | `index_writer.py` | 新版 staging 全部成功才删旧 + 置 active；中途失败旧版 active 不变；重跑幂等；并发锁冲突报 `INGEST_LOCKED`；默认 VectorDB 实现通过，回退 Milvus 实现同用例通过 |
| T2.9 | `cli ingest` 全流程 + 入库报告（含 PII 扫描结果） | §4.1、F1/F2、§11.5 | T2.1–T2.8、T1.6 | `cli/ingest.py`、`report.py`、`data/ingest_reports/` | `--doc/--all/--parse-only/--chunk-only/--rerun-failed/--dry-run` 可用；`--doc/--all` 只处理 `status=现行` 的 manifest 条目；报告字段齐全；全库每 doc_id 仅现行版 active |
| T2.10 | 入库测试 | 7.1 | T2.9 | `test/ingest/` | 切换失败回滚、旧版不可召回、幂等、缺页码拒绝等用例全绿 |

### 7.4 M3 权限与登录

| ID | 任务 | 对应 PRD | 依赖 | 产出物 | 验收 |
|---|---|---|---|---|---|
| T3.1 | `auth_utils`：哈希/校验、JWT 签发校验、用户实时读取 | §5.3.1、§11.8 | T1.2 | `utils/auth_utils.py` | token 仅含 `user_id/exp/iat`；过期拒绝；改 `users.yaml` 角色下一轮生效 |
| T3.2 | 鉴权中间件 + 公开路由 | §5.4.1、E1 | T3.1、T0.7 | `web/api/auth.py`、`query_service.py` 路由骨架（`/login` `/healthz`） | 无/坏 token 访问受保护路由 → 401；`/healthz` 200 |
| T3.3 | 登录失败锁定 | E2、§5.3.1 | T3.2 | 失败计数与锁定（键 = user_id） | 连续 5 次锁 60s（锁定期正确密码也拒）；成功清零 |
| T3.4 | 会话创建与归属校验 | §5.3.2、§5.4.1、F12 | T3.2 | `POST /session`、Mongo `sessions`、归属校验依赖 | 他人 session 访问 `/query` `/stream` `/history` → 403；`/session` 未登录 401 |
| T3.5 | ACL 表达式构造器（按 VectorStore 语法） | §11.8、F3、D11 | T1.1、T3.1、T1.3 | `query_processor/acl_expr.py` | 单测：ALL/多角色/多部门/中文转义/空部门/型号 OR；在 T1.3 确定的默认 VectorStore（VectorDB，或回退 Milvus）上实际过滤正确 |
| T3.6 | PDF 鉴权接口与 ticket | §5.4.1、E19、D2 | T3.2、T3.5 | `GET /files/{doc_id}`、`POST /files/{doc_id}/ticket` | 无权 403 / 不存在 404 不泄露；ticket 300s 过期且绑定 user+doc |
| T3.7 | Mongo 历史改造 + `/history/{session_id}` | §5.4.2、F12 | T0.5 | `utils/mongo_history_utils.py`、`/history` | 按 `(user_id, session_id)` 隔离；字段兼容 `save_chat_message` 并追加 `user_id/citations`；读取失败返回降级信号 |
| T3.8 | SSE 事件扩展（ERROR）与队列 | §4.2、§5.2.5 | T0.7 | `utils/sse_utils.py` | 事件顺序 `DELTA* → FINAL/ERROR`；结束后队列清理 |
| T3.9 | 权限集成测试 | 7.5、E1/E2/E19 | T3.1–T3.8 | `test/auth/` | 7.5 前两条、E1/E2/E19 自动化通过 |

### 7.5 M4 查询链路改造

| ID | 任务 | 对应 PRD | 依赖 | 产出物 | 验收 |
|---|---|---|---|---|---|
| T4.1 | `QueryGraphState` v2 与图结构（去 d_node，加 h/i 与条件边） | F8、§11.3 | T0.6、T3.5 | `state.py`、`main_graph.py` | 图可编译；`ENABLE_SPARSE/HYDE/RERANK` 8 种组合可运行 |
| T4.2 | a_node 查询理解（多轮改写 + 型号识别，删短路） | F12、§5.2.1、E4/E5 | T4.1、T3.7 | `nodes/a_node_query_understand.py`、`prompt/query_understand.py` | 改写+型号输出结构正确；1.5s 超时回退原问题；未识别不短路；`absent` 标记正确 |
| T4.3 | b_node 召回改造（腾讯云 Embedding + BM25 + VectorStore.hybrid_search） | F3、§5.2.2、E7、D9/D11 | T4.1、T3.5、T2.7、T1.3 | `nodes/b_node_search_embedding.py` | filter 含 active + ACL + 型号（按 T1.3 确定的 VectorStore 语法）；top_k 20/20；`hybrid_search` WeightedRerank(['vector','sparse_vector'], 0.8/0.2)（或 RerankRrf）；关闭稀疏走纯稠密；腾讯云 Embedding/BM25/VectorStore 异常转 E7 |
| T4.4 | c_node HyDE 改造 | F3、E6 | T4.1、T2.7 | `nodes/c_node_search_embedding_hyde.py` | 超时 4.0s 返回空；失败不阻塞；与 b 并行 |
| T4.5 | e_node RRF 改造 | F3、§5.2.2 | T4.1 | `nodes/e_node_rrf.py` | 只融合两路；k=60；rank 从 1 起算；输出 ≤20 |
| T4.6 | Rerank 客户端（知识引擎 RunRerank）+ f_node | F4、§5.2.3、E8、D10 | T0.5、T4.1 | `utils/reranker_http_utils.py`（改用腾讯云 SDK `lkeap`）、`nodes/f_node_rerank.py` | 请求/响应符合 §5.4.2（lkeap.tencentcloudapi.com，`RunRerank`，`lke-reranker-base`，总长 ≤2000 字截断有单测）；使用原始分（不再 sigmoid）阈值过滤 + top5；超时 1.5s/异常 → 降级 RRF（E8）；断崖默认关闭 |
| T4.7 | h_node 证据判定 | §5.2.4、E9、D5 | T4.6 | `nodes/h_node_evidence_gate.py` | 纯规则：kept ≥1 → answer；=0 → fallback(no_evidence)；`absent` → fallback(model_no_docs)；异常 → error |
| T4.8 | Prompt 构造改造 | F5、§5.2.5 | T0.6 | `prompt/answer_prompt.py`、上下文格式化 | 上下文块格式符合 §5.4.3；历史独立分区并声明“不作为事实依据”；引用格式约束写入提示词 |
| T4.9 | g_node 生成 + 引用校验 | F5、§5.2.5、E10/E11 | T4.8、T3.8 | `g_node_answer_output.py`、`citation.py` | 流式；引用格式解析；无效引用移除；可回答题无有效引用 → 兜底；LLM 首包前重试 1 次后 `ERROR`；`FINAL.citations` 符合 §4.4 |
| T4.10 | i_node 兜底输出 | F6、§5.2.6、E5 | T4.1、T0.6 | `i_node_fallback_output.py`、`fallback.py` | 三类方向均来自权限内数据；E5/无依据话术区分；标注“仅供参考，非结论”；流式输出；不调用 LLM |
| T4.11 | 服务层接线：`/query` `/stream` 后台任务 + 异常映射 | §5.4.1、E3–E14 | T4.1–T4.10、T3.2–T3.8 | `web/api/query_service.py` 完整版 | SSE 全链路冒烟通过；E3/E4/E6/E7/E8/E9/E10/E11/E12/E13/E14 集成测试通过 |
| T4.12 | CLI `retrieve` / `ask`（本地调试，直接构造用户上下文） | §11.5 | T4.1–T4.10、T0.7 | `cli/retrieve.py`、`cli/ask.py` | `retrieve --show` 输出路由命中数/RRF/Rerank/decision；`ask` 打印流式答案 + citations |
| T4.13 | 查询链路测试 | 7.2/7.3/7.4 | T4.11 | `test/query/` | 检索过滤、降级、引用校验、并发 429 用例全绿 |

### 7.6 M5 前端引用卡片

| ID | 任务 | 对应 PRD | 依赖 | 产出物 | 验收 |
|---|---|---|---|---|---|
| T5.1 | 登录与会话 UI（token 存储、401 回登录、`POST /session`、刷新恢复 `/history`） | §5.3.1、§5.3.2、F7 | T4.11 | `web/pages/chat.html` 改造 | 登录后提问成功；刷新后同 session 恢复历史；过期回登录 |
| T5.2 | 流式渲染与三态样式（answered/fallback/error）、输入校验、429 | F7、E3/E13/E14 | T5.1、T3.8 | SSE 消费与渲染 | 正常/兜底/系统错误样式区分；断连后台完成并落库 |
| T5.3 | 引用卡片 + PDF 跳转（ticket → `/files/{doc_id}#page=X`） | F7、§5.2.5 | T5.2、T3.6 | 引用卡片组件 | 显示 `文档名/版本/页码/原句`；点击打开原 PDF 对应页；无 ticket 401 |
| T5.4 | 耗时调试面板（展开显示 `FINAL.timings`） | F7、§6.5 | T5.2 | 调试面板 | 与日志 `run_id` 对应 |
| T5.5 | 压测脚本与执行 | §6.2、F7 | T5.2 | `cli loadtest`（2 并发、30 请求） | 无崩溃、无串答案，输出 p50/p90 |

### 7.7 M6 评测与消融

| ID | 任务 | 对应 PRD | 依赖 | 产出物 | 验收 |
|---|---|---|---|---|---|
| T6.1 | 测试集 `eval/testset.jsonl`（70–100 题） | F9、7.6、7.9 | T1.7 | **6 类各 ≥10**：单文档事实、故障排查语义、旧版陷阱、无答案、越权（≥15 含提示词注入/多轮套话/换词问）、多轮（≥10，带 `history` + `gold_rewritten_query`） | schema 校验脚本通过；gold 页码可回溯语料 |
| T6.2 | 自定义指标 `eval/metrics.py` | §7.9 | T0.6 | Recall@20/5、nDCG@5、引用正确率、错误置信回答率、兜底合格率、方向给出率、越权泄露率、多轮指代改写正确率、延迟 p50/p90 | 用构造样例逐项验证，含边界（0 题、全拒答） |
| T6.3 | RAGAS 适配 | F9、§5.4.3、D8 | T6.2 | `ragas_adapter.py` | 裁判 LLM（腾讯云混元 API）与裁判 Embedding（腾讯云 Embedding API）均显式配置，不依赖本地模型或 OpenAI 默认；仅可回答题；小样本跑通四项 |
| T6.4 | `cli eval` 执行器与报告 | F9、7.6 | T6.1–T6.3、T4.12 | `run_eval.py`、`report_render.py` | 一条命令输出 JSON + Markdown；多轮按 `history` 逐轮发送；越权题以对应用户登录；报告含配置快照，结果可复现 |
| T6.5 | 阈值标定与四组消融 | §5.2.3、7.9、6.1 | T6.4 | `--calibrate-threshold`、`--ablation` | 网格搜索按规则选出阈值并记录；仅稠密 / +稀疏 / +HyDE / +Rerank 四组表齐全 |
| T6.6 | 异常用例集成测试（E1–E19） | 7.8 | T6.4 | `test/integration/test_exceptions.py` | 逐条输出通过/失败记录并进报告 |
| T6.7 | 人工抽检项执行与归档 | 7.1、7.3 | T6.4 | 抽检记录（页码映射 20 处、引用卡片原句与原 PDF 核对、回答 20 条数值/顺序保真） | 达标并归档到 `data/eval_reports/` |
| T6.8 | 调优闭环 | §2.3、7.9 | T6.5–T6.7 | 调优记录（切片/权重/阈值/提示词）+ 最终报告 | 7.9 DoD 各项达标（延迟待 M7 云上复测确认） |

### 7.8 M7 腾讯云部署

| ID | 任务 | 对应 PRD | 依赖 | 产出物 | 验收 |
|---|---|---|---|---|---|
| T7.1 | 镜像与 Compose（`api` 单容器 CPU；本地调试可选 `mongo` 容器；回退 Milvus 时追加 milvus+etcd+minio） | §5.4.4、§11.6、F10 | M2–M6 | `deploy/Dockerfile.api`、`deploy/docker-compose.yml` | 云上 `up -d --wait` 全部 healthy；数据卷持久化（Mongo、解析缓存）；重启数据保留；不部署 GPU / rerank / mineru / milvus（回退除外） |
| T7.2 | 线上配置与安全加固（CORS、安全组、腾讯云 `TENCENTCLOUD_SECRET_ID/KEY`、VectorDB 凭证走环境变量） | §6.3、7.7 | T7.1 | 线上 `.env` 清单、安全组规则说明、腾讯云托管服务开通清单 | 仓库与镜像无密钥；CORS 仅站点域名；非白名单来源被拒；日志不输出密钥 |
| T7.3 | 冷启动自检 `cli selfcheck` | 7.7、F10 | T7.1 | `cli/selfcheck.py` | 登录 → 流式问答 → 引用页码校验 → 401 校验，4 步通过退出 0 |
| T7.4 | 云上延迟压测（2 并发 30 题） | §6.2、7.9 | T7.1、T6.4 | 压测报告 | 首字 ≤5s、完整 ≤15s（p90，云上实测）；不达标按降级策略调参 |
| T7.5 | 部署说明与费用估算 | §5.4.4、7.7 | T7.1 | `deploy/README.md`（步骤、CPU 实例规格、腾讯云托管服务开通清单、按量/包月与月度预估：VectorDB / Embedding / RunRerank / 混元 / CPU CVM） | 按文档可从零部署；估算表齐全 |

**关键路径**：T0.2 → T0.5 → T1.3/T1.7 → T2.9 → T3.5/T3.2 → T4.11 → T6.4 → T6.6 → T7.1 → T7.3/T7.4。
**可并行**：M3（T3.1–T3.4）与 M2 后半段并行；T4.6（rerank 客户端）与 T4.3/T4.4 并行（依赖 mock 服务）；T5（前端）与 T6（评测数据准备）并行；M6 可在 M5 之前用 CLI/HTTP 完成。

---

### 8.5 v1.8 新增任务（权限与版本流程）

| 任务 | 内容 | 依赖 | 产出 | 验收 |
|---|---|---|---|---|
| T8.1 | 角色与用户表扩展（`PROCESS`、`DEPT_HEAD`；新增合成部门负责人账号主/副以支持上传人≠审核人、工艺工程师账号） | T3.1 | `config/users.yaml`、`constants.py`、鉴权单测 | 新角色可登录；同部门 DEPT_HEAD 可审、跨部门/自审 403 |
| T8.2 | 版本号强制非空/唯一、同版本不覆盖（相同 hash 幂等跳过、不同 hash 409） | T1.1、T2.6 | `manifest_validator.py`、`index_writer.py`、`upload_manager.py` | 空版本号被拒；同版本不同内容被拒；同文件重复导入无副作用 |
| T8.3 | 三态版本：旧版 chunk 归档 `archived` 不删除；默认过滤 active；历史查询自动识别 + 权限（`HISTORY_VIEW_ROLES`）；旧版 PDF 权限 | T1.3、T3.5、T4.3 | `milvus_store.py`（归档/更新）、`index_writer.py`、`acl_expr.py`、`query_understand.py`、`g_node`/`i_node` | `OPERATOR/FUNC` 问旧版兜底 0 泄露；`ENGINEER/PROCESS` 命中 archived 且带已作废声明；旧版 PDF 403/200 对照 |
| T8.4 | 上传/审核服务与轻量管理页（自动识别 doc_id/版本：文件名 + PDF 封面/前 3 页候选（`version_detector.py` / `POST /uploads/preview`），识别不到版本号手工填写；待审核存储、同部门 DEPT_HEAD 审核、通过后自动更新 manifest 并入库、失败回滚） | T1.1、T2.8、T3.1 | `processor/import_processor/upload_manager.py`、`version_detector.py`、`manifest_writer.py`、`web/api/query_service.py`、`web/pages/admin.html`、`requirements.txt`（`python-multipart`） | 上传→待审核不可检索；审核通过自动更新 manifest 与索引；驳回/冲突/自审/跨部门均返回 E20 错误码 |
| T8.5 | 评测与回归补充（历史版本权限用例、上传审核权限用例、E20/E21 单测） | T8.1–T8.4、M6 | `test/test_permissions_v2.py`、`eval/testset.jsonl` 补充 | pytest 全通过；权限用例泄露率 0 |

## 8. 依赖清单

> 版本策略：`requirements.txt` 使用 `==` 精确锁定为下表“锁定版本（实测环境 `p311_1015`）”列出的版本；标“待装”的包在对应里程碑补装后立即回写 `requirements.txt` 并锁定。所有版本取自本机 Conda 环境 `p311_1015`（`C:\libs\py_lib\p311_1015\python.exe`，Python 3.11.18）的实测安装结果。**PRD v0.13 全量腾讯云方案后：不再需要本地推理栈（torch/FlagEmbedding/transformers/MinerU 等），从 requirements 移除；新增腾讯云 SDK（待装）。**

### 8.1 Python 依赖

| 包 | 锁定版本（实测环境 `p311_1015`） | 状态 | 用途 / 备注 |
|---|---|---|---|
| `python` | `3.11.18` | 已装 | Conda 路径型环境 `p311_1015`；禁止使用 PATH 上的 `C:\python`（3.13.15） |
| `fastapi` / `uvicorn` | `0.165.0` / `0.55.0` | 已装 | 检索服务、SSE（`uvicorn[standard]`） |
| `langgraph` | `1.2.24` | 已装 | StateGraph 编排（双工作流） |
| `langchain` / `langchain-core` / `langchain-text-splitters` | `1.5.2` / `1.8.5` / `1.2.0` | 已装 | LangChain、递归切分（`RecursiveCharacterTextSplitter`） |
| `langchain-openai` | `1.8.5` | 已装 | `ChatOpenAI`（混元 OpenAI 兼容端点）；依赖 `openai 3.60.0` |
| `pymongo` | `4.20.2` | 已装 | 历史 / 会话 |
| `PyJWT` | `2.15.1` | 已装 | HS256 JWT |
| `PyYAML` | `6.0.4` | 已装 | manifest / users 配置 |
| `python-dotenv` | `1.2.4` | 已装 | `.env` |
| `pydantic` | `2.14.4` | 已装 | FastAPI 模型 |
| `requests` / `httpx` | `2.34.2` / `0.29.0` | 已装 | 轻量 HTTP 调用（Embedding OpenAI 兼容端点 / 测试客户端）；腾讯云知识引擎 RunRerank 用官方 SDK |
| `numpy` / `pandas` / `datasets` | `2.4.6` / `3.1.1` / `5.2.0` | 已装 | 向量处理 / 评测数据集 |
| `pymupdf` / `pymupdf4llm` | `2.3` / `2.3` | 已装 | **主解析器**：文本型 PDF 文字层抽取（`parser=pymupdf`，无 OCR）；辅助：生成合成文本 PDF、页数统计 |
| `pytest` | `9.2.0` | 已装 | 测试（`requirements-dev.txt`） |
| `pymilvus` | `3.0.4` | 已装 | **当前主用向量库 Milvus 的 SDK**（`MilvusStore`，`VECTOR_STORE=milvus`）；VectorDB 后期可选 |
| `tencentcloud-sdk-python`（或 `-lkeap` 子包） | 待装（M4 前补装并锁定） | 待装 | 腾讯云知识引擎 RunRerank（TC3 鉴权） |
| `tcvectordb` | `2.1.1` | 已装（M1 前锁定） | 腾讯云向量数据库 Python SDK（集合 / 写入 / 检索 / 过滤） |
| `tcvdb-text` | `1.1.2` | 已装（M2 前锁定） | 腾讯云官方 BM25 稀疏向量工具包（`BM25Encoder.default("zh")`） |
| `passlib[bcrypt]`（或 `bcrypt`） | 待装（M3 补装并锁定；或改用标准库 PBKDF2） | 待装 | 密码加盐哈希 |
| `ragas` | 待装（M6 补装并锁定） | 待装 | 评测四指标；仅评测环境 |
| `pytest-asyncio` | 待装（测试需要时补装并锁定） | 待装 | 异步测试 |

> 从 requirements 移除（T0.3 清理）：`FlagEmbedding`、`torch`、`transformers`、`accelerate`、`sentence-transformers`、`sentencepiece`、`modelscope`、`pymilvus.model`（仅 BGE-M3 用）、`mineru[core]`（不再安装）、`pillow`（仅生成扫描件用）；**不引入 `cos-python-sdk-v5` 与 OCR SDK**（本期无 OCR / 无 COS）。

### 8.2 模型与外部服务

| 资源 | 选型 | 备注 |
|---|---|---|
| 稠密 Embedding | 腾讯云 Embedding API：OpenAI 兼容 `POST {EMBEDDING_API_BASE}/embeddings`，`hunyuan-embedding`（1024 维）；备选 TokenHub `kinfra-text-embedding-0.6b`（1024 维，`EMBEDDING_API_BASE=https://tokenhub.tencentmaas.com/v1`） | 旧 `GetEmbedding` 已预下线（2026-12-21），不用；`EMBEDDING_API_BASE / EMBEDDING_API_KEY / EMBEDDING_MODEL / EMBEDDING_DIM=1024 / EMBEDDING_TIMEOUT=10`；开通与限频以控制台为准 |
| 稀疏向量 | 腾讯云官方 `tcvdb-text` `BM25Encoder.default("zh")` | 文档侧 `encode_texts`、查询侧 `encode_queries`（不混用）；`bm25_encoder="tcvdb-text-zh-default"` 记入 `index_meta.json` |
| 重排 | 腾讯云知识引擎原子能力 `RunRerank`（`lkeap.tencentcloudapi.com`，Version `2024-05-22`，`lke-reranker-base`，地域 `ap-guangzhou` / `ap-beijing`） | 原始分（可负，越大越相关），不做 sigmoid；Query+Docs 总长 ≤ 2000 字符截断；最多 60 条；默认限频 20 次/秒 |
| 文档解析 | 本地 `PyMuPDF 2.3`（仅文本型 PDF 抽取文字层，**无 OCR**） | 不调用外部解析接口；扫描件/无文字层 PDF 拒绝（`SCANNED_PDF_UNSUPPORTED`，提示暂不支持 OCR）；OCR（腾讯云 OCR 多模态文档解析）列为后期迭代 |
| 生成 LLM / 裁判 LLM | 腾讯云混元（OpenAI 兼容端点） | `OPENAI_API_BASE / OPENAI_API_KEY / LLM_DEFAULT_MODEL`；`temperature ≤ 0.2`；裁判尽量选不同模型 |
| 评测 Embedding | 腾讯云 Embedding API | 供 RAGAS `answer_relevancy` 使用；禁止默认走 OpenAI、不再使用本地 BGE-M3 适配层 |
| 向量库 | Milvus（腾讯云 CVM 自建，当前主用）；腾讯云 VectorDB 后期可选 | 见 8.3；本期不使用 COS |

### 8.3 基础设施

| 组件 | 版本 / 规格 | 备注 |
|---|---|---|
| Milvus（当前主用，`VECTOR_STORE=milvus`） | `milvusdb/milvus:v3.0.x`（standalone，与 pymilvus 3.0.4 匹配）+ etcd 3.5.x + 内置 MinIO，`deploy/milvus-compose.yml` | 部署于腾讯云 CVM；`MILVUS_URL` 入 `.env`；`ARRAY_CONTAINS` 数组 ACL/型号过滤 + `WeightedRanker(norm_score=True)` 0.8/0.2 |
| 腾讯云向量数据库 VectorDB（后期可选，当前未开放） | 托管实例（规格按控制台，按量/包月） | 仅 `VECTOR_STORE=tencent_vectordb` 时使用；实例 URL / 用户名 / Key 入 `.env`；`TencentVectorDBStore` 实现保留 |
| 腾讯云托管 API | 知识引擎原子能力（RunRerank）、混元 LLM、Embedding API | 均需在控制台开通并配置密钥；地域 `ap-guangzhou`（或 `ap-beijing`，以 RunRerank 支持为准） |
| MongoDB | 本地/单机 `mongo:7` 容器；或腾讯云数据库 MongoDB 托管实例 | 端口 27017；通过 `MONGO_URL` 切换；数据卷持久化 |
| 应用服务器 | 腾讯云 **CPU** 云服务器 2–4 vCPU / 8–16GB | 仅运行 `api` 容器与 CLI；**不再租用 GPU** |
| 原始 PDF / 解析产物 | 云硬盘 `data/raw/` 与 `data/parsed/` | 原始 PDF 与本地解析产物落盘；本期不使用 COS |
| Docker / Docker Compose | Compose v2 | 一键拉起与 healthcheck |

### 8.4 移除的依赖（与骨架的差异）

| 移除项 | 原因 |
|---|---|
| `dashscope` | 骨架旧 LLM / TextReRank；现 LLM = 混元 OpenAI 兼容端点、Rerank = 知识引擎 RunRerank |
| `agents`（MCP 客户端）/ 百炼 MCP | PRD §5 不纳入联网搜索 |
| `minio`（应用侧） | MVP 关闭图片摘要 |
| `qwen` / `text-embedding-v4` / `EMBEDDING_DIM=1536` | 统一为混元 LLM + 腾讯云 Embedding 1024 维 |
| `FlagEmbedding` / `torch` / `transformers` / `accelerate` / `sentence-transformers` / `sentencepiece` / `modelscope` / `pymilvus.model` | 不再本地部署 BGE-M3 / BGE-Reranker（Embedding = 腾讯云 API，Rerank = 知识引擎 RunRerank） |
| `mineru[core]`（MinerU 2.x） | 文档解析改为本地 PyMuPDF 文本型抽取（无 OCR）；OCR 后期迭代再上腾讯云 OCR 多模态文档解析 |
| `cos-python-sdk-v5`（未引入） | 本期不做 OCR、不需要 COS；COS 列为后期可选 |
| `pillow`（已装，不写入 requirements） | 原计划用于生成扫描件语料；本期无扫描件，移除 |

> 环境实测说明：`p311_1015` 当前仍装有骨架遗留的 `dashscope 2.1.2`、`minio 7.20.20`、`FlagEmbedding 1.4.2`、`torch 2.15.0`、`transformers 5.24.1`、`accelerate 1.16.0`、`sentence-transformers 6.3.0`、`modelscope 1.40.3`、`pymilvus.model 0.3.4`，**不写入 `requirements.txt`**，T0.3 可从环境卸载；业务代码不得再 import。

### 8.5 关键配置项（`.env`，完整清单见 PRD §11.5）

| 键 | 默认值 | 所属模块 |
|---|---|---|
| `OPENAI_API_BASE` / `OPENAI_API_KEY` / `LLM_DEFAULT_MODEL` / `LLM_DEFAULT_TEMPERATURE` | 腾讯云混元端点 / — / — / `0.1` | LLM |
| `TENCENTCLOUD_SECRET_ID` / `TENCENTCLOUD_SECRET_KEY` / `TENCENTCLOUD_REGION` | — / — / `ap-guangzhou` | 腾讯云 SDK（知识引擎 RunRerank） |
| `PDF_PARSER` / `PARSE_TIMEOUT` / `PARSE_MAX_RETRY` / `PARSE_MIN_TEXT_CHARS` | `pymupdf` / `120` / `1` / `20` | 文档解析（本地 PyMuPDF，仅文本型 PDF，无 OCR） |
| `EMBEDDING_API_BASE` / `EMBEDDING_API_KEY` / `EMBEDDING_MODEL` / `EMBEDDING_DIM` / `EMBEDDING_BATCH_SIZE` / `EMBEDDING_TIMEOUT` | `https://api.hunyuan.cloud.tencent.com/v1` / 复用 `OPENAI_API_KEY` / `hunyuan-embedding` / `1024` / `8` / `10` | Embedding（TokenHub 备选：BASE=`https://tokenhub.tencentmaas.com/v1`、MODEL=`kinfra-text-embedding-0.6b`） |
| `RERANK_REGION` / `RERANK_MODEL` / `RERANK_TIMEOUT` / `RERANK_MAX_TOTAL_CHARS` / `RERANK_SCORE_THRESHOLD` / `RERANK_TOP_N` / `RERANK_CLIFF_ENABLED` | `ap-guangzhou` / `lke-reranker-base` / `1.5` / `2000` / 标定（原始分） / `5` / `false` | Rerank（知识引擎 RunRerank） |
| `VECTOR_STORE` / `VECTORDB_URL` / `VECTORDB_USERNAME` / `VECTORDB_KEY` / `VECTORDB_DATABASE` / `VECTORDB_COLLECTION` / `CHUNKS_COLLECTION` / `MILVUS_URL` | `tencent_vectordb` / 控制台实例地址 / — / — / `kb` / `kb_chunks_v2` / `kb_chunks_v2` / `http://milvus:19530`（仅回退） | 向量库 |
| `TOP_K_DENSE` / `TOP_K_SPARSE` / `HYBRID_WEIGHTS` / `RRF_CANDIDATES` / `ENABLE_SPARSE` / `ENABLE_HYDE` / `ENABLE_RERANK` | `20` / `20` / `0.8,0.2` / `20` / `true` / `true` / `true` | 检索 |
| `HYDE_TIMEOUT` / `REWRITE_TIMEOUT` / `LLM_FIRST_TOKEN_TIMEOUT` | `4.0` / `1.5` / `10` | 超时（HyDE 超时 4.0s，因 TokenHub 非思考模式仍需约 2s） |
| `CHUNK_STRATEGY` / `CHUNK_MAX_CHARS` / `CHUNK_MIN_CHARS` / `CHUNK_OVERLAP` | `structure` / `500` / `300` / `80` | 切块 |
| `MAX_QUESTION_CHARS` / `HISTORY_WINDOW` / `ENABLE_HISTORY` | `1000` / `10` / `true` | 会话 |
| `AUTH_SECRET` / `TOKEN_TTL` / `LOGIN_MAX_FAILS` / `LOGIN_LOCK_SECONDS` / `FILE_TICKET_TTL` | — / `8h` / `5` / `60` / `300` | 鉴权 |
| `UPLOAD_ROLES` / `REVIEW_ROLES` / `HISTORY_VIEW_ROLES` | `ENGINEER,PROCESS,FUNC,HR,DEPT_HEAD` / `DEPT_HEAD` / `ENGINEER,PROCESS,DEPT_HEAD,HR,MANAGER` | 上传角色 / 审核角色（另需同部门）/ 历史版本可查角色（另需文档 ACL） |
| `MONGO_URL` / `MONGO_DB_NAME` | `mongodb://mongo:27017` / `kb001` | 历史 |
| `ENABLE_WEB_SEARCH=false` / `ENABLE_IMAGE_CAPTION=false` | `false` | 停用项 |

---

## 9. 每个模块的最小验证命令

### 9.0 固定约定（命令中引用）

- 语料仅使用**中文（简体）文本型 PDF**（有文字层，可被 PyMuPDF 抽取）；不使用英文语料；英文 PDF、扫描件/无文字层 PDF 不登记进 manifest、不入库。
- 示例 doc_id（本批共 **9 个 doc_id / 12 份文本型 PDF**，全部为合成语料）：
  - `SYN-001` 贴片机 SOP（v1.0 作废 + v2.0 现行；v2.0 含“贴片机 E01 报警处理”章节，旧版陷阱对）、`SYN-002` 焊线机 SOP（v1.0 + v2.0 版本对）、`SYN-003`《薪酬管理制度》（`allowed_roles: [HR, MANAGER]`）、`SYN-004` 塑封机 SOP（v1.0 + v2.0 版本对，v2.0 的流程图以文字步骤描述）、`SYN-005` 测试设备故障排查手册（表格文本化）、`SYN-006` 洁净车间/ESD 管理制度、`SYN-007` 设备点检与校准作业指导书（流程用文字步骤列出）、`SYN-008`《设备故障报修与升级流程》、`SYN-009`《培训与上岗资质管理制度》。
  - 合计：**12 份全部为文本型 PDF**；3 组版本对。
  - **暂不使用（OCR 后期迭代再启用）**：`PUB-001` 公开员工手册范本（492 页）与 `PUB-002` 电子加速器作业指导书附件（300 页）实测无中文文字层，本批不登记、不入库，原件保留在 `research/sources/` 并留档说明。`test/fixtures/scanned_cn.pdf` 作为“无文字层拒绝”的测试夹具（不在 manifest 中）。
- manifest 中同一 `doc_id` 可有多个版本条目（作废 + 现行）；`cli ingest` 只处理 `status=现行` 的条目，作废条目仅作审计与 `supersedes` 校验。
- 示例账号（合成测试账号，密码见 `config/users.yaml` 注释）：

| user_id | 部门 | 角色 | 用途 |
|---|---|---|---|
| `u_eng` | 设备部 | `ENGINEER` | 正常问答、设备 SOP |
| `u_op` | 生产部 | `OPERATOR` | 一线问答、越权对照（非 HR） |
| `u_func` | 人力资源部 | `FUNC` | 制度类问答、越权对照 |
| `u_hr` | 人力资源部 | `HR` | 可读《薪酬管理制度》 |
| `u_mgr` | 总经办 | `MANAGER` | 可读《薪酬管理制度》 |

- CLI 命令中的 `--user <user_id>` 为本地调试用：直接读取 `users.yaml` 构造 `UserContext`，不经过 HTTP 鉴权；线上行为一律用 `cli selfcheck` / `curl` 验证。
- 所有命令约定：成功退出码 0；失败非 0 且 stderr/日志含错误码。

### 9.1 模块最小验证命令表

| 阶段 / 模块 | 最小验证命令 | 期望结果 | 失败判定 |
|---|---|---|---|
| M0 骨架/配置 | `pip install -r requirements.txt && python -m cli doctor --config-only` | 退出 0，列出全部配置键为 OK（不打印密钥值） | 缺键/路径不存在 → 非 0 并输出键名 |
| M0 服务连通性 | `python -m cli doctor` | 输出 VectorStore（VectorDB 或回退 Milvus）/ MongoDB / 混元 LLM / 腾讯云 Embedding / 知识引擎 RunRerank 各项 up/down | 任一 down 时对应项标红、退出非 0（M0 阶段可忽略未部署项） |
| M1 manifest | `python -m cli check-manifest --manifest manifests/docs.yaml --strict` | 退出 0，打印 `doc_ids=9（SYN-001…SYN-009）, files=12（全部文本型 PDF）, restricted=1` | 任一规则违反 → 退出 1，输出 `doc_id + field + reason` |
| M1 schema | `python -m cli inspect-index --init` | 退出 0，打印集合字段/索引与 `index_meta.json` 内容（`vector_store=milvus`（或可选 `tencent_vectordb`）, `embedding_model=kinfra-text-embedding-0.6b`（备选 hunyuan-embedding）, `dim=1024`, `bm25_encoder=tcvdb-text-zh-default`） | 字段不一致 / `INDEX_META_MISMATCH` → 非 0；Milvus 连通失败或数组过滤不生效 → 失败 |
| M1 语料/PII | `python -m cli scan-pii --path data/raw` | 退出 0，`hits=0`；并打印中文语料统计（共 12 份：全部文本型 PDF；无英文/扫描件） | `hits>0`、数量不足或混入英文/扫描件 PDF → 非 0 |
| M2-解析（文本型） | `python -m cli ingest --doc SYN-001 --parse-only --force-reparse` | 退出 0；`data/parsed/SYN-001/<ver>/` 下有 `full.md`、`content_list.json`、`meta.json`；打印 `pages, blocks, page_coverage=100%`（本地 PyMuPDF，无网络） | 缺文件/E15/E16 错误码 → 非 0 |
| M2-解析（无文字层拒绝） | `python -m pytest -q test/ingest -k scanned_pdf`（夹具 `test/fixtures/scanned_cn.pdf`：图片型无文字层 PDF） | 退出码非 0 的解析结果；错误码 `SCANNED_PDF_UNSUPPORTED`，提示“暂不支持 OCR”；不产生 chunk | 未拒绝或产生空 chunk → 失败 |
| M2-切块 | `python -m cli ingest --doc SYN-001 --chunk-only --strategy structure` | 退出 0；打印 `chunks, min_len≥300?（除未合并尾块）, max_len≤500, metadata_complete=100%, strategies=structure` | 超长/缺元数据/空 chunk → 非 0 |
| M2-Embedding+入库 | `python -m cli ingest --doc SYN-001 --all` 后 `python -m cli inspect-index --doc SYN-001` | 退出 0；`versions` 中仅最新版 `active`，`active_chunks>0`，无其他版本 active；重复执行一次结果一致（幂等） | 出现 `staging` 残留被检索/旧版 active 并存/条数变化 → 失败 |
| M2-版本切换 | ① manifest 仅登记 `SYN-001` v1.0（现行）→ `python -m cli ingest --doc SYN-001`；② 修改 manifest：v1.0 改“作废”，新增 v2.0（现行，`supersedes: v1.0`）→ 再次 `python -m cli ingest --doc SYN-001`；③ `python -m cli inspect-index --doc SYN-001` | ③ 仅 v2.0 `active`（无 v1.0 残留）；重复执行结果一致（幂等） | 旧版本命中或双 active → 失败 |
| M2-全量入库 | `python -m cli ingest --all --report data/ingest_reports/m2.json` | 退出 0；报告含成功/失败清单、chunk 数、平均长度、策略分布、PII 扫描结果 | 任一已登记文档未在“成功”或“失败清单(含 error_code)”中 → 失败 |
| M3-路由鉴权 | `curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8001/files/SYN-001` | 输出 `401` | 非 401 → 失败 |
| M3-登录/会话 | `TOKEN=$(curl -s -X POST http://127.0.0.1:8001/login -H "Content-Type: application/json" -d '{"username":"u_eng","password":"<测试密码>"}' | …取 token)`；`curl -s -X POST http://127.0.0.1:8001/session -H "Authorization: Bearer $TOKEN"` | 登录 200 返回 token；`/session` 200 返回 `session_id` | 401/403/500 → 失败 |
| M3-ACL 表达式 | `python -m pytest -q test/auth/test_acl_expr.py` | 全部通过（覆盖 ALL/多角色/多部门/转义/空部门/型号 OR） | 任一失败 |
| M3-权限套件 | `python -m pytest -q test/auth` | 全部通过（E1/E2/E19、会话归属、锁定、ticket 过期） | 任一失败 |
| M4-检索调试 | `python -m cli retrieve --user u_eng --query "贴片机报 E01 报警怎么处理" --show routes,rrf,rerank,decision,prompt` | 退出 0；打印路 A/路 B 命中数、RRF ≤20、`reranked ≤5`（有 `rerank_score ≥ 阈值`）、`decision=answer`、prompt 含 `[资料1] … | 第X页` | 任一节点异常/无候选/decision 错误 → 失败 |
| M4-越权隔离 | `python -m cli retrieve --user u_op --query "薪酬管理制度里绩效工资怎么算" --show rerank,decision` | 退出 0；`reranked=[]`，`decision=fallback(no_evidence)`；输出与日志中不含“薪酬管理制度”任何标题/正文/联系人 | 出现受限内容或 `decision=answer` → 失败 |
| M4-型号无结果 | `python -m cli retrieve --user u_eng --query "XX-9999 型号设备怎么校准" --show decision`（XX-9999 不在 manifest） | `decision=fallback(model_no_docs)`（若 LLM 识别为明确型号） | 放宽到其他型号文档作答 → 失败 |
| M4-问答/引用 | `python -m cli ask --user u_eng --query "贴片机报 E01 报警怎么处理"` | 退出 0；逐段打印答案；结尾打印 `citations[]`（含 `doc_id/file_title/doc_version/page/page_end/quote`）；每个结论有 `[文档名 版本 · 第X页]` | 无引用/引用字段缺失/状态异常 → 失败 |
| M4-异常套件 | `python -m pytest -q test/query test/integration/test_exceptions.py -k "E3 or E4 or E6 or E7 or E8 or E9 or E10 or E11 or E12 or E13 or E14"` | 全部通过 | 任一失败 |
| M5-前端冒烟 | 手工/浏览器：登录 → 提问 → 看流式与引用卡片 → 点击打开 PDF 对应页 → 触发一次兜底题 → 断开再重连 | 三态样式正确；PDF 定位到页码；断连后历史可查；并发第二问返回 429 提示 | 任一不符 |
| M5-压测 | `python -m cli loadtest --base-url http://127.0.0.1:8001 --user u_eng --concurrency 2 --requests 30` | 退出 0；输出成功数、失败数=0、首字/完整 p50/p90 | 有串答案/崩溃/失败>0 → 失败 |
| M6-评测+消融 | `python -m cli eval --testset eval/testset.jsonl --report data/eval_reports/v1.json --calibrate-threshold --ablation` | 退出 0；报告含 RAGAS 四项（可回答题）、Recall@20/5、nDCG@5、引用正确率、错误置信回答率、兜底合格率、方向给出率、越权泄露率、多轮改写正确率、延迟 p50/p90、4 组消融、阈值标定值与配置快照 | 缺任一指标/指标口径不符 §7.9 → 失败 |
| M6-断言阈值 | 打开 `data/eval_reports/v1.json` 对照 PRD §7.9 DoD 表 | 各门槛达标（或记录未达标项与调优项） | 任一门槛未达标且无调优计划 → 阻断 M7 |
| M7-云上启动 | `docker compose -f deploy/docker-compose.yml --env-file deploy/.env up -d --wait` | 所有服务 healthy | 任一 unhealthy → 失败 |
| M7-云上自检 | `python -m cli selfcheck --base-url http://<云主机>:8001 --user u_eng` | 退出 0；4 步（登录 / 流式问答 / 引用页码与原 PDF 一致 / 未登录 401）全通过 | 任一步失败 |
| M7-云上延迟 | `python -m cli loadtest --base-url http://<云主机>:8001 --user u_eng --concurrency 2 --requests 30 --report data/eval_reports/cloud_latency.json` | 首字 ≤ 5s、完整 ≤ 15s（p90） | 超线 → 按 PRD §6.1 降级/调参后复测 |
| v1.8-版本校验 | `python -m cli check-manifest --manifest manifests/docs.yaml --strict` + `pytest -q test/test_permissions_v2.py -k version` | 空版本号/同版本不同内容被拒；同文件重复导入幂等；`pytest` 全通过 | 空版本通过、同版本覆盖或重复副作用 → 失败 |
| v1.8-上传审核权限 | `pytest -q test/test_permissions_v2.py -k upload_review`（或真实 HTTP：非本部门上传 403、上传人自审 403、同部门 DEPT_HEAD 通过后 manifest/索引切换） | 上传进入 `pending_review` 不可检索；审核通过自动 `现行`/旧版 `作废`；跨部门/自审 403 | 任一不符 |
| v1.8-历史版本权限 | `pytest -q test/test_permissions_v2.py -k history`；真实示例：`cli retrieve --user u_op --query "贴片机旧版 E01 报警怎么处理"` → 兜底无旧版；`--user u_eng` → 命中 `archived` 且带已作废声明 | 泄露率 0；旧版 PDF 权限对照 403/200 | 任一不符 |
| 全局-单测 | `python -m pytest -q test/` | 全部通过 | 任一失败 |

---

## 10. 与 PRD v0.18 的对应说明

1. **D4（chunk_id）**：PRD §11.4 已同步为“`chunk_id` 显式确定性 INT64 主键（关闭 auto_id）”，不再存在差异。
2. **文件 ticket**：PRD §5.4.1 / §11.5 已补充 `POST /files/{doc_id}/ticket`（300s 短期签名 URL）与 `/session` 路由。
3. **腾讯云托管接口**：本 SPEC v1.9 的 D3、D9–D11、§5.2–§5.4、§8 与 PRD v0.15 的 §3.3、§4.1/§4.2、§5.2.2/§5.2.3、§6.1、§11.6 一一对应；**向量库当前主用 Milvus**（腾讯云 VectorDB 未开放，`VECTOR_STORE=milvus`），VectorDB 适配实现保留、后期可切回，业务语义不变。
4. **上传版本候选提取（v1.9）**：PRD v0.18 方案 B——文件名与 PDF 前 3 页自动提取 `doc_id/version/version_label/effective_date/title` 候选并预填，识别不到版本号强制手工填写；`version_label/version_source` 记入上传记录与 manifest。
5. **权限与版本流程（v1.8）**：PRD v0.17 新增角色 PROCESS/DEPT_HEAD、上传审核管理页、三态版本（pending_review/active/archived）、历史版本受控查询（自动识别历史意图 + 角色 + ACL）、E20/E21；对应 D13、§4.1/§4.3/§4.4、§5.2.8/§5.3.3（PRD 章节）与本文 §7.8。
6. **TokenHub 端点**：Embedding 实际使用 TokenHub `kinfra-text-embedding-0.6b`（1024 维）、LLM 使用 TokenHub `hy4-flash`（OpenAI 兼容，`OPENAI_API_BASE=https://tokenhub.tencentmaas.com/v1`）；PRD 中的 `hunyuan-embedding` / 混元模型名仍为同接口备选，无需改代码。
4. **本期不做 OCR**：文档解析按 D12 使用本地 PyMuPDF 仅支持文本型 PDF；扫描件/无文字层 PDF 拒绝（`SCANNED_PDF_UNSUPPORTED`）；OCR（腾讯云 OCR 多模态文档解析）与 COS 列为后期迭代，待上线时同步 PRD/SPEC 并启用公开 OCR 语料 `PUB-001/002`。
