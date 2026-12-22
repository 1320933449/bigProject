# 项目对话摘要（供跨环境继续沟通 / 交接）

> 生成日期：2026-12-22。用途：换到其他环境继续开发时，配合 `CLAUDE.md`、`docs/PRD.md`、`docs/SPEC.md` 快速恢复上下文。
> 本文件只记录需求决策、进度、命令和待办，不包含任何真实密钥/密码。

## 1. 项目一句话

半导体封测（OSAT）企业内部知识库 RAG 问答助手：基于中文 SOP / 设备手册 / 制度 PDF，仅在“现行版本 + 当前用户权限内”检索，回答必须带 `[文档名 版本 · 第X页]` 原文引用；找不到依据走兜底给方向，绝不编造。

- 仓库：https://github.com/1320933449/bigProject （本地 `c:\project2`，`main` 分支）
- 最新已推提交：`7750c04`（权限与版本流程增强）
- 代码基线说明：以 `C:\rags`（knowledge_base_1015）为骨架参考，在 `c:\project2` 按原结构改造；`C:\rags` 保持只读未改。

## 2. 环境与配置

- Conda 路径型环境 `p311_1015`：`C:\libs\py_lib\p311_1015\python.exe`（Python 3.11.18；Git Bash 用 `PY="/c/libs/py_lib/p311_1015/python.exe"`）
- 禁止使用 PATH 上的 `C:\python\python.exe`（3.13）
- 主要依赖：langgraph 1.2.24、langchain 1.5.2、langchain-openai 1.8.5、pymilvus 3.0.4、tcvdb-text 1.1.2、tcvectordb 2.1.1、ragas 0.4.4、pymupdf 2.3、fastapi 0.165.0、PyJWT 2.15.1、python-multipart 0.0.34 等（见 `requirements.txt`）
- `.env`（不入库）关键变量名：`OPENAI_API_BASE/KEY`、`LLM_DEFAULT_MODEL`、`LLM_REASONING_EFFORT=none`、`EMBEDDING_API_BASE/KEY/MODEL`、`TENCENTCLOUD_SECRET_ID/KEY/REGION`、`RERANK_*`、`VECTOR_STORE=milvus`、`MILVUS_URL`、`MONGO_URL`、`AUTH_SECRET`、`UPLOAD_ROLES/REVIEW_ROLES/HISTORY_VIEW_ROLES`、`RAGAS_JUDGE_MODEL`
- 当前实际外部服务：
  - LLM：腾讯云 TokenHub OpenAI 兼容端点 `https://tokenhub.tencentmaas.com/v1`，模型 `hy4-flash`（`LLM_REASONING_EFFORT=none` 关闭思考链；首字约 0.6s）
  - Embedding：TokenHub `kinfra-text-embedding-0.6b`（1024 维）
  - 稀疏：`tcvdb-text` `BM25Encoder.default("zh")`
  - 重排：腾讯云知识引擎原子能力 LKEAP `RunRerank`（`lkeap.tencentcloudapi.com`，`lke-reranker-base`，原始分阈值 `RERANK_SCORE_THRESHOLD=-0.4351`）
  - 向量库：腾讯云 CVM 自建 Milvus（`deploy/milvus-compose.yml`，集合 `kb_chunks_v2`）——腾讯云 VectorDB 未开放，`TencentVectorDBStore` 保留后期可选
  - 向量库/Mongo 最近一次记录地址：CVM 公网 `118.126.104.128`（19530 / 27017）；**最后一次检查该地址 19530/27017 超时**，CVM 可能关机或 IP 又变化，继续前需在腾讯云控制台确认当前公网 IP 并更新 `.env` 的 `MILVUS_URL` / `MONGO_URL`
  - RAGAS 裁判 LLM：TokenHub `deepseek-v4-pro-0813`（关闭思考）；裁判 Embedding：TokenHub `kinfra-text-embedding-0.6b`
- 语料与文档：`manifests/docs.yaml`（12 份合成中文 PDF / 9 个 doc_id：SYN-001…009，含 3 组版本对、受限《薪酬管理制度》`allowed_roles: [HR, MANAGER]`）；`config/users.yaml` 共 14 个合成账号（测试口令统一 `Test@12345`）

## 3. 已确认的关键需求/口径

### 3.1 总口径与文档版本
- 文档解析：**本地 PyMuPDF 2.3**（仅文本型 PDF，无 OCR；扫描件拒绝 `SCANNED_PDF_UNSUPPORTED`）。中途讨论过 MinerU（已同步后按要求回退），**当前以 PyMuPDF 为准**。
- 版本来源：`manifests/docs.yaml`（`doc_id + version + status 现行/作废 + supersedes`）；同一 doc_id 至多一个现行版本；版本号强制非空且唯一（空字符串拒绝）。
- chunk 状态：`staging`（不可检索）→ `active`（现行，默认检索只查这个）→ `archived`（作废归档，不删除，仅受控历史查询可查）。
- 切换流程：staging 写入 → 旧版 active 归档为 archived（不删除）→ 新版 active；保留幂等写入（确定性 chunk_id `blake2b(doc_id:version:index)` 低 63 位 + upsert）与条件清理；同版本重传不覆盖（文件 SHA-256 相同幂等跳过，不同拒绝 `VERSION_CONFLICT`）；低于现行版拒绝 `VERSION_TOO_LOW`。
- 未识别到设备型号不短路：全库检索当前用户可访问的现行版；型号明确库中无 → E5 兜底，不自动放宽。
- 历史版本：问题里自动识别历史意图（旧版/历史版本/已作废/以前怎么规定等，`history_intent`）→ 有权限角色可查 `archived`（仍受文档 ACL 约束）；答案首行声明 `【已作废版本，仅供追溯，不得作为现行操作依据】`，不与现行版混答；旧版 PDF 访问同权限。

### 3.2 权限与上传审核（PRD v0.17）
- 角色：`ENGINEER`（设备工程师）、`PROCESS`（工艺工程师）、`OPERATOR`（技术员/操作工）、`FUNC`（职能员工）、`HR`、`MANAGER`、`DEPT_HEAD`（部门负责人/审核人）、`ALL`（公共角色）
- 查看权限始终以文档 ACL（`allowed_roles` 含 ALL 或用户角色，或 `allowed_departments` 含用户部门）为准；动作权限矩阵：
  - 查看现行版：所有登录用户 + 文档 ACL
  - 查看历史版本：`ENGINEER / PROCESS / DEPT_HEAD / HR / MANAGER` + 文档 ACL；`OPERATOR / FUNC` 不可（走兜底“当前账号无权查看历史版本”，不暴露旧版存在）
  - 上传：`ENGINEER / PROCESS / FUNC / HR / DEPT_HEAD`，仅限本部门文档；`OPERATOR / MANAGER` 不可上传
  - 审核发布/驳回：同部门 `DEPT_HEAD`，且上传人 ≠ 审核人（四眼原则；每个部门有主/副两个合成负责人账号）
- 上传/审核流程：上传 → `pending_review`（`data/uploads/<upload_id>.json` + PDF，不进 manifest/向量库）→ 审核通过自动保存到 `data/raw/<doc_id>/<doc_id>-v<version>.pdf`、更新 manifest（旧版作废、新版现行、`supersedes`）、入库（staging → 旧 active 归档 → 新 active）；失败回滚 manifest；驳回记录原因。
- 新增异常：E20（上传/审核/版本冲突：`UPLOAD_INVALID/UPLOAD_FORBIDDEN/VERSION_CONFLICT/VERSION_TOO_LOW/PENDING_EXISTS/REVIEW_FORBIDDEN/UPLOAD_NOT_FOUND`）、E21（`HISTORY_FORBIDDEN` 无权历史版本/旧版 PDF）。
- 管理页：`web/pages/admin.html`；接口：`GET /admin.html`、`POST /uploads/preview`、`POST /uploads`、`GET /reviews/pending`、`POST /reviews/{upload_id}/approve`、`POST /reviews/{upload_id}/reject`；原 PDF：`/files/{doc_id}?version=`、`/files/{doc_id}/ticket?version=`。

### 3.3 上传版本候选自动提取（方案 B，PRD v0.18）
- 企业资料文件名/标题经常没版本号：上传时先 `POST /uploads/preview` 自动识别候选并预填表单：
  - 文件名：`<doc_id>-v<version>.pdf`
  - PDF 前 3 页：文件编号/受控编号（匹配/作为 doc_id）、版本号/版本/版次/修订号/Rev/Ver/Version（数字点、`第X版`→X.0、`Rev.B` 只记 label 需人工填数字版本）、生效日期、封面标题（与现有现行文档标题规范化相似度 ≥0.75 提示匹配候选，不自动合并）
  - 识别不到版本号 → 输入框留空并强制人工填写；禁止自动生成假版本
- 上传记录与 manifest 增加可选审计字段 `version_label`、`version_source`（filename / pdf_cover / manual）。

### 3.4 评测
- PRD 75 题评测集：`eval/testset.jsonl`（6 类：单文档事实 12 / 故障排查语义题 12 / 旧版陷阱 12 / 无答案 12 / 越权题 15 / 多轮指代题 12）；生成脚本 `tool/build_eval_testset.py`
- 模板 RAGAS 小评测（用户提供模板，已确认口径）：
  - `eval/test.csv`：10 题，UTF-8 BOM，列 `question,ground_truth`，question 前缀 `问题名：`
  - `eval/evaluate.py`：调 `runner.run_query`（默认 `u_eng`）取 answer/contexts → RAGAS 5 项指标（Faithfulness、Answer Relevancy、Answer Correctness、Context Precision、Context Recall）→ 输出 `eval/test_result.csv`（UTF-8 BOM，9 列，None/NaN→0）
  - 裁判：腾讯云 TokenHub 高阶 `deepseek-v4-pro-0813`（关闭思考），Embedding 走 TokenHub
  - 已支持 `--version v2` 输出带版本后缀文件：`eval/test_result_v2.csv`、`eval/test_result_detail_v2.json`（不覆盖旧结果）
- 最近一次模板评测结果（`eval/test_result.csv`，旧版未加后缀）：Faithfulness 0.9767、Answer Relevancy 0.8926、Answer Correctness 0.8447、Context Precision 0.775、Context Recall 1.0
- PRD 75 题 v1 评测（`data/eval_reports/v1.json`，本地）：
  - Recall@20 1.0；Recall@5 0.9583；nDCG@5 0.9009；无答案兜底 1.0 / 方向 1.0；越权泄露 0/15；延迟首字 p50/p90 3.69/4.47s、完整 4.15/5.11s
  - 未达标项：RAGAS faithfulness 0.6375 / answer_relevancy 0.7792（门槛 0.90/0.85）；引用正确率/多轮改写口径已修待复跑；四组消融因当时 CVM 断连全部 errors（未完成）
  - 阈值标定结果：`RERANK_SCORE_THRESHOLD=-0.4351`
- 历史遗留：M5 Web 自检（`selfcheck`/`loadtest`/浏览器冒烟）、M6 完整复跑（含消融 + RAGAS）、M7 云部署尚未完成。

## 4. 代码结构与关键文件

- `config/`：`app_config.py`、`auth_config.py`（含 UPLOAD/REVIEW/HISTORY_VIEW 角色）、`users.yaml`、`vector_store_config.py`、`embedding_config.py`、`lm_config.py`、`reranker_config.py`、`parser_config.py`
- `processor/common/`：`constants.py`、`error_codes.py`、`schemas.py`、`vector_store/`（`base.py`、`milvus_store.py`、`tencent_vectordb_store.py`）
- `processor/import_processor/`：`parsers/pymupdf_parser.py`、`chunkers/`、`validators/manifest_validator.py`、`manifest_writer.py`、`version_detector.py`、`upload_manager.py`、`index_writer.py`、`pipeline.py`、`embedding.py`
- `processor/query_processor/`：`main_graph.py`（a→[b∥c]→e→f→h→g/i）、`runner.py`、`state.py`、`query_understand.py`、`acl_expr.py`、`citation.py`、`fallback.py`、`nodes/`（a/b/c/e/f/h/g/i）
- `web/`：`api/query_service.py`（全部路由）、`api/auth.py`、`pages/chat.html`、`pages/admin.html`
- `cli/`：`python -m cli doctor|check-manifest|ingest|inspect-index|scan-pii|retrieve|ask|eval|selfcheck|loadtest`
- `eval/`：`testset.jsonl`、`test.csv`、`evaluate.py`、`test_result.csv`、`test_result_detail.json`
- `tool/`：`build_synthetic_corpus.py`、`build_eval_testset.py`、`logger.py`
- `deploy/`：`milvus-compose.yml`、`Dockerfile.api`、`docker-compose.yml`、`README.md`
- `docs/`：`PRD.md`（v0.18）、`SPEC.md`（v1.9）、`CHAT_SUMMARY.md`（本文件）
- 测试：`test/test_*` 与 `test/test_permissions_v2.py`，当前 **81 passed**

## 5. 常用命令

```bash
PY="/c/libs/py_lib/p311_1015/python.exe"
cd /c/project2

$PY -m pytest -q test/                                   # 全量单测（81 passed）
$PY -m cli check-manifest --manifest manifests/docs.yaml --strict
$PY -m cli scan-pii --path data/raw
$PY -m cli doctor                                        # 需 Milvus/Mongo 在线
$PY -m cli ingest --all                                  # 需 Milvus + TokenHub
$PY -m cli retrieve --user u_eng --query "贴片机报 E01 报警怎么处理" --show routes,rerank,decision
$PY -m cli ask --user u_eng --query "贴片机报 E01 报警怎么处理"
$PY eval/evaluate.py --version v2                        # RAGAS 模板评测，输出 test_result_v2.csv
$PY -m cli eval --testset eval/testset.jsonl --report data/eval_reports/v2.json --calibrate-threshold --ablation
$PY -m cli selfcheck --base-url http://127.0.0.1:8001 --user u_eng
```

## 6. 待办 / 注意事项

1. **CVM 连通性**：最近记录公网 IP `118.126.104.128` 的 19530/27017 超时；先到腾讯云控制台确认实例运行状态与当前公网 IP，更新 `.env` 的 `MILVUS_URL` / `MONGO_URL` 后再跑需要 Milvus/Mongo 的命令。
2. **评测 v2 未跑**：CVM 恢复后执行 `python eval/evaluate.py --version v2`（结果写到 `eval/test_result_v2.csv`）；再跑 75 题评测 v2（含四组消融 + RAGAS）。
3. **归档真实链路待实测**：`MilvusStore.archive_doc` 依赖 Milvus `query` 返回向量字段；单元测试已用 fake store 覆盖，但真实 Milvus 上还需走一遍“上传新版 → 审核通过 → 旧版 archived → ENGINEER 查旧版命中 / OPERATOR 兜底”。
4. **管理页/接口 HTTP 冒烟**未做（`/admin.html`、上传/审核接口、历史 PDF 403/200）。
5. **历史能力范围**：M5 前端自检/压测、M7 云部署未做；旧骨架文件仍保留但不在主链路（可后续清理）。
6. **安全提醒**：`.env` 未入库；原始聊天记录 `C:\Users\admin\.claude\projects\c--project2\bad49f11-b2d0-4cd9-b465-fa7fa5a4d4b3.jsonl` 含此前粘贴过的密钥，对外分享前注意处理；建议轮换已暴露的腾讯云 SecretKey 等。
