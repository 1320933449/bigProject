# 腾讯云部署说明（deploy/README.md）

> 对应 PRD v0.14 / SPEC v1.5：外部能力全部走腾讯云托管接口（混元 LLM、腾讯云 Embedding API、知识引擎 RunRerank、腾讯云向量数据库 VectorDB）；文档解析为本地 PyMuPDF（文本型 PDF，无 OCR）；本期无 COS、无 GPU。

## 1. 腾讯云资源准备（控制台开通）

| 服务 | 用途 | 需要记录到 `.env` 的信息 |
|---|---|---|
| 腾讯云混元（OpenAI 兼容端点） | 生成 / 查询改写 / HyDE / 评测裁判 | `OPENAI_API_BASE`、`OPENAI_API_KEY`、`LLM_DEFAULT_MODEL` |
| 腾讯云 Embedding API（OpenAI 兼容 `/v1/embeddings`） | 稠密向量（`hunyuan-embedding`，1024 维） | `EMBEDDING_API_BASE`、`EMBEDDING_API_KEY`（可复用混元 Key）、`EMBEDDING_MODEL`、`EMBEDDING_DIM=1024` |
| 知识引擎原子能力 `RunRerank`（地域 ap-guangzhou / ap-beijing） | 重排（原始分） | `TENCENTCLOUD_SECRET_ID`、`TENCENTCLOUD_SECRET_KEY`、`TENCENTCLOUD_REGION` / `RERANK_REGION` |
| 腾讯云向量数据库 VectorDB（托管实例） | 稠密 + 稀疏混合检索、ACL 过滤 | `VECTORDB_URL`、`VECTORDB_USERNAME`、`VECTORDB_KEY`、`VECTORDB_DATABASE`、`VECTORDB_COLLECTION=kb_chunks_v2` |
| 腾讯云数据库 MongoDB（可选） | 会话与多轮历史（或使用 compose 内 mongo 容器） | `MONGO_URL`、`MONGO_DB_NAME` |

> 回退方案（D11）：若 `T1.3` 在真实 VectorDB 上验证“数组 ACL/型号过滤 + hybrid_search”不通过，则设置 `VECTOR_STORE=milvus`，并在编排中追加 Milvus 3.0.x standalone（etcd + 内置 MinIO）容器（本期 MilvusStore 实现暂缓，启用前需补齐 `processor/common/vector_store/milvus_store.py`）。

## 2. 部署步骤

1. 准备一台腾讯云 **CPU** 云服务器（2–4 vCPU / 8–16 GB；无需 GPU），安装 Docker 与 Docker Compose v2。
2. 把仓库上传到服务器，进入 `deploy/`，复制 `deploy/.env.example`（即项目根 `.env.example`）为 `deploy/.env` 并填写上表信息（`AUTH_SECRET` 用足够长的随机串；`MONGO_URL=mongodb://mongo:27017`）。
3. 启动服务：`docker compose -f deploy/docker-compose.yml up -d --wait`（云上 `api` 容器为 CPU，无 GPU / rerank / mineru 容器）。
4. 把测试语料 PDF 放到 `data/raw/<doc_id>/` 并执行入库（容器内或本机，均可用 CLI）：
   - `docker compose -f deploy/docker-compose.yml exec api python -m cli check-manifest --strict`
   - `docker compose -f deploy/docker-compose.yml exec api python -m cli ingest --all`
5. 冷启动自检：`python -m cli selfcheck --base-url http://127.0.0.1:8001 --user u_eng`（4 步：healthz / login / 未登录 401 / 提问→SSE→引用字段）。
6. 访问 `http://<服务器地址>:8001/chat.html`（安全组仅放行白名单 IP；生产环境用 Nginx + HTTPS 反代，CORS 收紧为站点域名）。

## 3. 费用估算（按量 / 包月对比，示例口径，以腾讯云控制台实际价格为准）

| 项 | 规格示例 | 计费方式 | 说明 |
|---|---|---|---|
| CPU 云服务器（api + mongo） | 4 vCPU / 16 GB | 包月约 ¥200–400/月，或按量 | 常驻；单机单 worker |
| 腾讯云向量数据库 VectorDB | 入门规格（0.5–1 CU） | 按量（小时）/ 包月 | 小规模语料（万级 chunk 以内）成本低；包月更省 |
| 混元 LLM | 按 token 后付费 | 按量 | 150 次/天 × 每次 ~2–4k token，月成本约几十元量级 |
| 腾讯云 Embedding API | 按 token 后付费 | 按量 | 入库一次性 + 查询少量（约 QPS < 0.1） |
| 知识引擎 RunRerank | 按 token 后付费 | 按量 | 每次 5 候选 × ≤2000 字符，成本很低 |
| MongoDB | 自建容器（含在 CPU 实例）或托管基础版 | — | 托管版按规格包月 |
| 对象存储 COS | 本期不使用 | — | OCR 后期迭代时再评估 |

> GPU：无需租用（已去除本地 BGE / MinerU / 自建 Rerank）；总量按 150 次/天、≤ 2 并发估算。
> 成本控制建议：学习期先用按量计费 + 用完停机；稳定后 CPU 实例与 VectorDB 改包月。
