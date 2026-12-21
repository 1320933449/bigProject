# 腾讯云部署说明（deploy/README.md）

> 对应 PRD v0.15 / SPEC v1.6：外部能力走腾讯云（混元/TokenHub OpenAI 兼容端点、Embedding API、知识引擎 RunRerank）；向量库因腾讯云 VectorDB 当前未开放，使用**腾讯云 CVM 自建 Milvus 3.0.x**（`VECTOR_STORE=milvus`，编排见 `deploy/milvus-compose.yml`）；文档解析为本地 PyMuPDF（文本型 PDF，无 OCR）；本期无 COS、无 GPU。

## 1. 腾讯云资源准备（控制台开通）

| 服务 | 用途 | 需要记录到 `.env` 的信息 |
|---|---|---|
| 腾讯云混元 / TokenHub（OpenAI 兼容端点） | 生成 / 查询改写 / HyDE / 评测裁判 | `OPENAI_API_BASE`、`OPENAI_API_KEY`、`LLM_DEFAULT_MODEL` |
| 腾讯云 Embedding API（OpenAI 兼容 `/v1/embeddings`） | 稠密向量（1024 维；TokenHub 备选 `kinfra-text-embedding-0.6b`） | `EMBEDDING_API_BASE`、`EMBEDDING_API_KEY`（可复用混元 Key）、`EMBEDDING_MODEL`、`EMBEDDING_DIM=1024` |
| 知识引擎原子能力 `RunRerank`（地域 ap-guangzhou / ap-beijing） | 重排（原始分） | `TENCENTCLOUD_SECRET_ID`、`TENCENTCLOUD_SECRET_KEY`、`TENCENTCLOUD_REGION` / `RERANK_REGION`（需开通并领取/购买资源包） |
| **Milvus 3.0.x（腾讯云 CVM 自建，当前主用）** | 稠密 + 稀疏混合检索、ACL 过滤 | `VECTOR_STORE=milvus`、`MILVUS_URL=http://<CVM 地址>:19530`、`CHUNKS_COLLECTION=kb_chunks_v2`（编排：`deploy/milvus-compose.yml`） |
| 腾讯云数据库 MongoDB（可选） | 会话与多轮历史（或使用 compose 内 mongo 容器） | `MONGO_URL`、`MONGO_DB_NAME` |

> 向量库决策（D11，PRD v0.15）：腾讯云 VectorDB 当前未开放，默认改为 **Milvus（`VECTOR_STORE=milvus`）**；`TencentVectorDBStore` 实现保留，后期 VectorDB 开放后改回 `VECTOR_STORE=tencent_vectordb` 并重新入库即可（`index_meta.json` 记录 `vector_store`，切换需重建索引）。

### 1.1 在腾讯云 CVM 上启动 Milvus（一次性）

1. 购买一台腾讯云 **CPU** CVM（Ubuntu 22.04/24.04，建议 **2 vCPU / 8 GB** 起步；无需 GPU），安全组放行 22；**19530 端口只放行你的出口 IP**（或不开公网，改用 SSH 隧道 `ssh -L 19530:127.0.0.1:19530 ubuntu@<CVM>`，本机 `MILVUS_URL=http://127.0.0.1:19530`）。
2. 安装 Docker 与 Docker Compose v2（如未预装）：
   ```bash
   curl -fsSL https://get.docker.com | sh
   sudo usermod -aG docker $USER && newgrp docker
   ```
3. 把仓库传到 CVM（或只传 `deploy/milvus-compose.yml`），启动 Milvus：
   ```bash
   docker compose -f deploy/milvus-compose.yml up -d
   docker compose -f deploy/milvus-compose.yml ps   # 三个容器 healthy 即可
   ```
4. 本机 `.env` 填 `VECTOR_STORE=milvus`、`MILVUS_URL=http://<CVM 公网 IP>:19530`（或隧道地址），然后验证：
   ```bash
   python -m cli doctor          # vector_store.ping 应为 up
   python -m cli inspect-index --init
   python -m cli ingest --all
   ```
5. 备注：镜像 `milvusdb/milvus:v3.0.0` 需与 `pymilvus 3.0.4` 匹配，如拉取失败或版本不一致，换成 Milvus 官方发布的 3.0.x tag；数据卷在 `deploy/volumes/`（已 `.gitignore`）。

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
