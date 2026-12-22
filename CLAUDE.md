# CLAUDE.md

本文件是本仓库的工作准则，供 Claude Code / 编码助手在本项目中工作时遵循。需求与接口的权威来源是 `docs/PRD.md` 与 `docs/SPEC.md`，本文件只做约束与速查。

## 项目目标（一句话）

半导体封测企业内部知识库 RAG 问答助手：基于中文 SOP / 设备手册 / 制度 PDF，仅在“现行版本 + 当前用户权限内”检索，回答必须带 `[文档名 版本 · 第X页]` 原文引用；找不到依据时走兜底给方向，绝不编造。

## 权威文档

| 文档 | 作用 |
|---|---|
| `docs/PRD.md`（v0.18） | 需求、范围、验收门槛（§7.9）、异常流程 E1–E19（§4.3）、骨架改造（§11）；外部能力**全为腾讯云托管接口**，文档解析为本地 PyMuPDF（文本型 PDF，**本期无 OCR / 无 COS**）；向量库当前为腾讯云 CVM 自建 **Milvus**（VectorDB 未开放，保留后期可选）；LLM 关闭思考链（`LLM_REASONING_EFFORT=none`）、`HYDE_TIMEOUT=4.0s`；v0.17 新增角色 PROCESS/DEPT_HEAD、上传/审核管理页、三态版本（pending_review/active/archived）、历史版本受控查询 |
| `docs/SPEC.md`（v1.9） | 目录结构（§2）、架构决策 D1–D12（§3）、公共契约（§4）、五模块接口（§5）、数据流（§6）、任务 T0.1–T7.5（§7）、依赖（§8）、最小验证命令（§9） |

冲突时：需求口径以 PRD 为准，接口 / 命令 / 任务编号以 SPEC 为准。发现文档不一致先提出，不要自行改口径。

## 运行环境

- **Conda 环境名**：`p311_1015`（Conda 路径型环境，注册路径 `C:\libs\py_lib\p311_1015`；`conda env list` 中显示为路径；`C:\libs\py_lib\p311_1015_1` 为未使用的副本，不要用）
- **Python 路径**：`C:\libs\py_lib\p311_1015\python.exe`（Python 3.11.18）
- **Conda 可执行文件**：`C:\anaconda\Scripts\conda.exe`（不在 PATH）；激活：`conda activate C:\libs\py_lib\p311_1015`。推荐直接用上面的 python 绝对路径，避免误用 PATH 上的 `C:\python\python.exe`（3.13.15，**禁止使用**）。
- **Git Bash 下**：`PY="/c/libs/py_lib/p311_1015/python.exe"`，后文命令均用 `$PY -m ...` 表示。
- **环境现状（已核实，SPEC §8 已按此同步锁定）**：Python 3.11.18；已装 langchain 1.5.2、langchain-core 1.8.5、langchain-openai 1.8.5、langgraph 1.2.24、langchain-text-splitters 1.2.0、pymilvus 3.0.4、pymilvus.model 0.3.4、FlagEmbedding 1.4.2、torch 2.15.0、transformers 5.24.1、accelerate 1.16.0、sentence-transformers 6.3.0、modelscope 1.40.3、fastapi 0.165.0、uvicorn 0.55.0、PyJWT 2.15.1、PyYAML 6.0.4、pymongo 4.20.2、python-dotenv 1.2.4、pydantic 2.14.4、requests 2.34.2、httpx 0.29.0、numpy 2.4.6、pandas 3.1.1、datasets 5.2.0、pymupdf 2.3、pillow 13.0.0、pytest 9.2.0、openai 3.60.0、tcvdb-text 1.1.2（含 mmh3 5.3.2）、tcvectordb 2.1.1（自动带入 cos-python-sdk-v5、grpcio 1.86.1 等传递依赖，业务代码只经 VectorStore 适配层 import tcvectordb）。
- **尚未安装（按任务补装后立即锁进 `requirements.txt`）**：`tencentcloud-sdk-python`（`-lkeap`，M4；RunRerank 已用标准库 TC3 实现，可不装）、`passlib[bcrypt]` 或 `bcrypt`（M3；当前已用标准库 PBKDF2 实现，可不装）、`ragas` 与 `pytest-asyncio`（M6）。
- **环境残留 / 不再使用**：环境里从骨架遗留的 `torch 2.15.0`、`FlagEmbedding 1.4.2`、`transformers 5.24.1`、`accelerate 1.16.0`、`sentence-transformers 6.3.0`、`sentencepiece 0.2.3`、`modelscope 1.40.3`、`pymilvus.model 0.3.4`、`dashscope 2.1.2`、`minio 7.20.20`、`pillow 13.0.0` **均不写入 `requirements.txt`**，业务代码不得 import；T0.3 可卸载。`pymilvus 3.0.4` 是当前主用 Milvus 向量库的 SDK（`VECTOR_STORE=milvus`）；`tcvectordb 2.1.1` 保留为后期可选实现，其传递依赖 `cos-python-sdk-v5` 已随包安装但业务代码不得直接 import；**不再安装 mineru；本期不引入 OCR SDK**。
- **版本注意**：`requirements.txt` 锁定为 SPEC §8 列出的实测版本（langchain 1.5.2 / langgraph 1.2.24 / pymongo 4.20.2 等）。**当前向量库为 Milvus**（`VECTOR_STORE=milvus`，腾讯云 CVM 自建 3.0.x + pymilvus 3.0.4，`deploy/milvus-compose.yml`）；腾讯云 VectorDB（`tcvectordb`）实现保留，待平台开放后可切回 `VECTOR_STORE=tencent_vectordb`（需重建索引）。Milvus 上必须实测 `hybrid_search`（dense COSINE + sparse IP + `WeightedRanker(norm_score=True)` 0.8/0.2）与数组 ACL/型号过滤 `ARRAY_CONTAINS`（先过滤后召回），禁止“检索后再过滤”。

## 技术栈锁定（不得擅自更换或新增）

- **语言**：Python 3.11（Conda 环境 `p311_1015`）
- **编排**：LangChain + LangGraph `StateGraph`，双工作流 `KBImportWorkflow`（离线入库）/ `KBQueryWorkflow`（在线问答）
- **文档解析**：**本地 PyMuPDF**（`pymupdf 2.3`，非外部接口）抽取**文本型 PDF**（有文字层）的文字：逐页文本块 + 页码（`page.number + 1`），输出 `full.md` + `content_list.json` + `meta.json`；**无 OCR**：扫描件/无文字层 PDF 拒绝（`SCANNED_PDF_UNSUPPORTED`，提示“暂不支持 OCR”）；OCR（腾讯云 OCR 多模态文档解析）与 COS 列为后期迭代
- **向量库**：当前使用 **Milvus**（腾讯云 CVM 自建 Milvus 3.0.x + `pymilvus 3.0.4`，默认 `VECTOR_STORE=milvus`，`MILVUS_URL=http://<CVM>:19530`，编排 `deploy/milvus-compose.yml`），集合 `kb_chunks_v2`，显式 INT64 主键 + `dense_vector`(1024, COSINE) + `sparse_vector`(BM25, IP) + 标量/数组字段；混合检索用 `AnnSearchRequest` 两路 + `WeightedRanker(0.8, 0.2, norm_score=True)`；过滤条件前置：`status == "active"` + ACL + 可选型号（`ARRAY_CONTAINS`）；**腾讯云 VectorDB（`tcvectordb 2.1.1`，`VECTOR_STORE=tencent_vectordb`）实现保留，待平台开放后可切回**——统一经 `processor/common/vector_store/` 适配层访问，业务代码不得直接调 SDK
- **Embedding**：腾讯云 Embedding API（OpenAI 兼容 `POST /v1/embeddings`，`EMBEDDING_MODEL=hunyuan-embedding`、`EMBEDDING_DIM=1024`；备选 TokenHub `kinfra-text-embedding-0.6b`；旧 `GetEmbedding` 已预下线，禁用）；稀疏 = BM25（`tcvdb-text` `BM25Encoder.default("zh")`：文档 `encode_texts`、查询 `encode_queries`，不得混用）
- **检索增强**：多路召回（原查询 ∥ HyDE）+ RRF（k=60，排名从 1 起算，候选池 20）+ 腾讯云知识引擎原子能力 `RunRerank`（`lkeap.tencentcloudapi.com`，Version 2024-05-22，`lke-reranker-base`，地域 `ap-guangzhou` / `ap-beijing`；返回原始分，可负，不做 sigmoid；Query+Docs 总长 ≤ 2000 字符，候选文本截断后送打分；阈值 `RERANK_SCORE_THRESHOLD` 以原始分标定 + top 5）
- **LLM**：腾讯云混元/TokenHub OpenAI 兼容端点（`ChatOpenAI`，`OPENAI_API_BASE / OPENAI_API_KEY / LLM_DEFAULT_MODEL`，流式，`temperature ≤ 0.2`；`LLM_REASONING_EFFORT=none` 关闭推理模型思考链：首字约 0.6s、生成节点约 2s；`HYDE_TIMEOUT=4.0s`、HyDE 提示词限 120 字）
- **存储**：MongoDB（本地调试容器或腾讯云数据库 MongoDB 托管；会话 + 多轮历史，按 `(user_id, session_id)`）、云硬盘 `data/raw/` 原始 PDF 与 `data/parsed/` 解析缓存、`data/index_meta.json`、入库/评测报告（本期不使用 COS）
- **服务**：FastAPI（端口 8001）+ SSE（`DELTA` / `FINAL` / `ERROR`）+ 静态页 `web/pages/chat.html` + 文档上传/审核管理页 `web/pages/admin.html`；鉴权 HS256 JWT（token 只含 `user_id`，角色实时读 `config/users.yaml`）+ 文档级 ACL + 文件 ticket（300s）；角色新增 `PROCESS`（工艺工程师）、`DEPT_HEAD`（部门负责人/审核人）；上传版本候选自动提取（方案 B：文件名 + PDF 封面前 3 页，识别不到手工填）与上传/审核/历史版本权限见 PRD v0.18 §5.2.8/§5.3.3/§5.4.1
- **评测**：RAGAS（仅在可回答题计算；裁判 LLM = 腾讯云混元 API，裁判 Embedding = 腾讯云 Embedding API，**不得走默认 OpenAI、不用本地 BGE-M3**）+ 自定义指标（Recall@20/5、nDCG@5、引用正确率、错误置信回答率、兜底合格率、方向给出率、越权泄露率、多轮改写正确率、延迟）
- **部署**：腾讯云 **CPU** 云服务器 + Docker Compose（`api` 单容器；本地调试可选 `mongo` 容器；仅回退时追加 `milvus+etcd+minio`）；**不再租用 GPU**；外部能力全部走腾讯云托管 API（混元 / Embedding / RunRerank / VectorDB）；PDF 解析在 `api`/CLI 本机完成
- **明确不用**：本地 BGE-M3 / BGE-Reranker / MinerU / torch 推理栈、自建 rerank 服务、GPU 实例、**OCR / 扫描件解析（后期迭代）**、**COS（本期不用）**、Chroma、Streamlit、DashScope、百炼 MCP 联网搜索、第三方 rerank API、OpenAI Embedding、应用侧 MinIO、xlsx 解析、图片 VL 摘要（默认关闭）、英文语料、商品名短路逻辑、父子块切片、Web 导入页 / `import_service`

## 编码规范（强制）

- **每一行代码都必须加中文注释**：逐行解释这一行在做什么 / 为什么这么写，让读者能顺着注释把代码读懂；不允许“整段只有一个笼统注释、单行无注释”的写法。
- 注释范围包括：Python 每一条可执行语句、配置项、字典 / 字段定义、过滤表达式、提示词模板、HTML/JS 关键行、脚本命令；`import` 行分组注明用途。
- 注释用简体中文：短句放行尾（`x = ...  # 说明`），长说明放语句上一行；注释必须与代码一致（改代码同步改注释）；禁止无意义注释（如“给变量赋值”）。
- 风格示例：`doc_id = meta.doc_id  # 取出文档唯一编号（同一逻辑文档的多个版本共用）`；`# 过滤表达式：只召回现行版，且当前用户命中任一角色或部门（先过滤后召回）`。

## 禁止事项（红线）

1. **检索无结果不得让 LLM 自由发挥**
   - 证据判定是纯规则：重排后**剩余候选数 = 0**（无候选，或全部低于 `RERANK_SCORE_THRESHOLD`）→ 必须走 `i_node_fallback_output` 兜底（`FINAL status=fallback`），**不得调用生成 LLM**；只有 `kept ≥ 1` 才进入 `g_node_answer_output`（不得再加 LLM 判定节点）。
   - 不得用模型自身知识补充、猜测步骤或“给个大概方向”；兜底方向只允许三类真实来源：① 权限内候选文档 / 章节；② 当前用户可访问文档在 manifest 中的 `department` / `contact`；③ 建议关键词。禁止编造，并必须标注“仅供参考，非结论”。
   - 检索 / Embedding API / 向量数据库不可用或知识库为空 → 走 SSE `ERROR`（E7），**不得伪装成“无依据”**。
   - 识别到具体设备型号但库中无该型号现行文档 → 兜底（E5），“知识库暂无该型号现行文档”，**不得自动放宽**到其他型号。
   - 生成后必须做引用校验：无效引用移除；可回答题最终无任何有效引用 → 整段替换为兜底（E11；流式场景以 `FINAL.status=fallback` + `FINAL.answer` 下发，前端覆盖已渲染文本）。
   - 历史对话只用于理解指代与意图，**不得作为事实依据**；上下文只来自 `reranked_docs`。
   - HyDE / 改写 / Rerank 失败只能降级到对应的安全路径（原查询 / RRF 顺序），不得跳过权限与现行版过滤。
2. **权限**：ACL 必须拼进向量库（当前 Milvus，`VECTOR_STORE=milvus`；VectorDB 可选）的过滤条件先过滤再召回（Dense、Sparse、HyDE 路同一过滤条件），**禁止“检索后再过滤”**；向量库访问必须走 `VectorStore` 适配层，不得绕过适配层直接调厂商 SDK；引用、兜底方向、历史、原 PDF 接口全链路同权限；员工个人薪资明细 / 个人信息**永不入库**；不设跨用户共享的答案或检索缓存。
3. **版本**：只检索与回答 `status == "active"` 的现行版；新版严格按「staging 写入 → 全部成功后删旧 → upsert 为 active」两阶段切换；旧版 chunk 不得留在索引中。
4. **数据与密钥**：`.env` 不入库；代码、日志、CLI 输出不得出现密钥或密码明文（含 `TENCENTCLOUD_SECRET_ID/KEY`、VectorDB 凭证、混元 / Embedding API Key）；语料只用**中文（简体）文本型 PDF** 合成脱敏文档（公开 OCR 文档 `PUB-001/002` 本批不使用），不登记、不使用英文语料与扫描件；`contact` 只填合成标识。
5. **范围**：不得引入未约定依赖或替换技术选型（见上；模型 / 文档 / Embedding / Rerank 只走腾讯云托管服务，向量库为已确认的腾讯云 CVM 自建 Milvus；VectorDB 后期可选）；不得顺手实现 PRD §8.2 / §8.3 明确不做的功能；不得擅自改字段名 / 事件格式 / 错误码（须与 SPEC §4、§5 一致）。
6. **仓库**：不要修改 `C:\rags` 原仓库（只读参考，改动只在本仓库）；未经用户明确要求不执行 `git commit` / `git push`。

## 每次修改后必须跑的验证命令

`PY="/c/libs/py_lib/p311_1015/python.exe"`（激活环境后可用 `python`）。命令契约见 SPEC §9.1。

- **通用（每次改动必跑）**：`$PY -m pytest -q test/`
- **按改动模块追加对应命令**（对应子命令尚未实现时，在总结中明确写出“未实现 / 未运行”，不得跳过不报）：

| 改动模块 | 验证命令 |
|---|---|
| 配置 / 骨架 | `$PY -m cli doctor --config-only`（服务可用时再跑 `$PY -m cli doctor`） |
| manifest / 语料 | `$PY -m cli check-manifest --manifest manifests/docs.yaml --strict`；`$PY -m cli scan-pii --path data/raw` |
| 解析 / 切块 / 入库 | `$PY -m cli ingest --doc SYN-001 --all`；`$PY -m cli inspect-index --doc SYN-001`；无文字层拒绝：`$PY -m pytest -q test/ingest -k scanned_pdf`（夹具 `test/fixtures/scanned_cn.pdf`） |
| 检索 + 拼 Prompt | `$PY -m cli retrieve --user u_eng --query "贴片机报 E01 报警怎么处理" --show routes,rrf,rerank,decision,prompt` |
| 权限 / 越权对照 | `$PY -m cli retrieve --user u_op --query "薪酬管理制度里绩效工资怎么算" --show rerank,decision`（必须 `decision=fallback`，且输出不含受限文档标题/正文/章节/联系人） |
| LLM 生成 + 引用 / 兜底 | `$PY -m cli ask --user u_eng --query "贴片机报 E01 报警怎么处理"`（答案须含 `[文档名 版本 · 第X页]` 引用与 `citations[]`） |
| 前端 / 全链路 | `$PY -m cli loadtest --base-url http://127.0.0.1:8001 --user u_eng --concurrency 2 --requests 30`；`$PY -m cli selfcheck --base-url http://127.0.0.1:8001 --user u_eng` |
| 评测 / 消融 | `$PY -m cli eval --testset eval/testset.jsonl --report data/eval_reports/latest.json --ablation` |

- 通过标准：退出码 0 且输出符合 SPEC §9.1 的“期望结果”；失败时如实贴出错误输出与错误码（对照 SPEC §4.1）。验收门槛见 PRD §7.9，异常流程 E1–E19 见 PRD §4.3。

## 工作方式

1. **当前阶段（用户已确认）**：暂不按“一次只实现一个模块、先给计划再改代码”的分步方式推进；按 PRD v0.18 / SPEC v1.9 的定稿口径整体实现 MVP（外部腾讯云接口做适配层，无凭证时用 fake 跑单测）。实现仍须遵守“编码规范（强制）”与 SPEC §4/§5 契约。
2. 若用户之后要求回到分步模式（一次一个模块、先计划后改代码），以用户明确要求为准。
3. 改动必须遵循 SPEC §4 公共契约（错误码 §4.1、SSE §4.2、REST §4.3、数据结构 §4.4）与 §5 五模块输入 / 输出接口；需要变更契约时同步更新 SPEC。
4. 完成后按验收项逐条报告，并贴出验证命令的真实结果（没跑或失败都要说明，不得声称通过）。
5. 遇到需求不清、与 PRD / SPEC 冲突或无依据可查的情况，停下来列出问题与建议默认方案，交用户裁决，不要自行扩大需求。
