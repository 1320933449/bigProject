"""检索服务（web/api/query_service.py，端口 8001，SPEC §4.3）。

路由：
- 公开：/login、/chat.html、/healthz
- 需登录：/session、/query、/stream/{session_id}、/history/{session_id}、/files/{doc_id}、/files/{doc_id}/ticket
- 流式：POST /query 后台跑 LangGraph，GET /stream/{session_id} 通过 SSE 推送 DELTA / FINAL / ERROR。
- 权限：JWT（user_id，角色实时读）+ session 归属校验 + 文档级 ACL（/files 与 ticket）。
"""
from __future__ import annotations  # 延迟类型解析

import os  # 读取环境变量
from contextlib import asynccontextmanager  # 应用生命周期（启动预热）
from pathlib import Path  # 静态页路径
from typing import Any, Optional  # 类型注解

import dotenv  # 加载 .env
import uvicorn  # ASGI 服务器
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, Query, Request, UploadFile  # FastAPI 组件
from pydantic import BaseModel  # 请求体模型
from starlette.middleware.cors import CORSMiddleware  # 跨域
from starlette.responses import FileResponse, StreamingResponse  # 文件与流式响应

from config.app_config import app_config  # 全局配置
from config.auth_config import auth_config  # 登录锁定等
from processor.common.constants import DOC_STATUS_CURRENT, DOC_STATUS_RETIRED, SSE_ERROR, SSE_FINAL, STATUS_ANSWERED, STATUS_FALLBACK  # 常量
from processor.common.error_codes import (  # 错误码
    AUTH_FORBIDDEN, AUTH_REQUIRED, FILE_NOT_FOUND, INPUT_INVALID, LOGIN_FAILED, LOGIN_LOCKED,
    GEN_FAILED, RETRIEVAL_UNAVAILABLE, SESSION_BUSY, KBError, HISTORY_FORBIDDEN,
    UPLOAD_INVALID, UPLOAD_FORBIDDEN, VERSION_CONFLICT, VERSION_TOO_LOW, PENDING_EXISTS, REVIEW_FORBIDDEN, UPLOAD_NOT_FOUND,
)
from processor.import_processor.validators.manifest_validator import load_doc_metas  # manifest 全量条目（含作废，用于历史版本 PDF 鉴权）
from processor.query_processor.acl_expr import can_access, can_view_history  # 文档级 ACL 与历史版本权限判断
from processor.import_processor import upload_manager  # 文档上传/审核管理（PRD v0.17）
from processor.query_processor.runner import new_run_id, run_query  # 查询工作流入口
from utils.auth_utils import (  # 鉴权工具
    authenticate, create_file_ticket, create_token, is_locked, register_login_failure,
    reset_login_failures, verify_file_ticket,
)
from utils.chat_store import get_chat_store  # 会话 / 历史存储（MongoDB）
from utils.sse_utils import create_sse_queue, push_to_session, sse_generator  # SSE 队列工具（沿用骨架）
from web.api.auth import (  # 鉴权依赖
    bearer_from_header, get_current_user, http_error, require_session_owner, user_from_token,
)

dotenv.load_dotenv(override=True)  # 加载 .env；override=True 使 .env 优先于系统已有环境变量


def _warmup() -> None:  # 服务启动预热：提前加载 BM25 词典与 Milvus 集合，避免首个用户请求承担冷启动耗时
    try:  # BM25 词典首次加载较慢（数秒），启动时预热
        from utils.embedding_utils import get_bm25_encoder  # 延迟导入
        get_bm25_encoder()  # 触发 BM25Encoder.default("zh") 单例加载
    except Exception:  # 预热失败不影响服务启动（首个请求会重试/报错）
        pass  # 忽略
    try:  # 触发向量库客户端连接与集合加载
        from processor.common.vector_store import get_vector_store  # 延迟导入
        get_vector_store().ping()  # 轻量连通性与集合加载
    except Exception:  # 向量库暂不可用不阻塞启动
        pass  # 忽略


@asynccontextmanager  # 生命周期上下文管理器
async def _lifespan(_app: FastAPI):  # 应用启动/关闭钩子
    _warmup()  # 启动时预热（同步执行，耗时数秒，仅一次）
    yield  # 交给应用运行


app = FastAPI(title="半导体封测企业内部知识库 RAG 问答助手", description="检索服务 API（端口 8001）", lifespan=_lifespan)  # 应用实例（带启动预热）

_cors_raw = os.getenv("CORS_ORIGINS", "*")  # 允许跨域的来源（逗号分隔；默认 * 便于本地联调）
_cors_origins = [o.strip() for o in _cors_raw.split(",") if o.strip()] or ["*"]  # 解析成列表
app.add_middleware(  # 注册 CORS 中间件
    CORSMiddleware,  # 中间件类
    allow_origins=_cors_origins,  # 允许来源
    allow_credentials=("*" not in _cors_origins),  # 通配来源时不能带凭证
    allow_methods=["*"],  # 允许方法
    allow_headers=["*"],  # 允许头
)

_active_sessions: set[str] = set()  # 正在处理中的 session（同一 session 并发 → 429，E13）


# ==================== 请求体模型 ====================
class LoginRequest(BaseModel):  # POST /login 请求体
    username: str  # 用户名（即 users.yaml 的 user_id）
    password: str  # 明文口令（仅经 HTTPS 传输，服务端做 PBKDF2 校验）


class QueryRequest(BaseModel):  # POST /query 请求体
    session_id: str  # 会话 ID（服务端 /session 创建并绑定用户）
    question: str  # 用户问题（1–1000 字）


class RejectRequest(BaseModel):  # POST /reviews/{upload_id}/reject 请求体
    reason: str = ""  # 驳回原因


# ==================== 公开路由 ====================
@app.get("/chat.html")  # 单页对话界面
async def get_chat_page() -> FileResponse:  # 返回静态 HTML
    html_path = Path(__file__).resolve().parent.parent / "pages" / "chat.html"  # web/pages/chat.html
    return FileResponse(html_path)  # 直接返回页面


@app.get("/admin.html")  # 文档上传/审核管理页（静态页，页面内复用 /login 获取 token）
async def get_admin_page() -> FileResponse:  # 返回静态管理页
    return FileResponse(Path(__file__).resolve().parent.parent / "pages" / "admin.html")  # web/pages/admin.html


@app.get("/healthz")  # 健康检查（公开，不泄露敏感信息）
async def healthz() -> dict[str, str]:  # 返回简单状态
    return {"status": "ok"}  # 固定 ok


@app.post("/login")  # 登录：账号 + 口令 → JWT
async def login(req: LoginRequest) -> dict[str, Any]:  # 返回 token 与用户信息
    username = (req.username or "").strip()  # 规范化用户名
    remain = is_locked(username)  # 查询是否处于锁定期
    if remain > 0:  # 锁定中
        raise http_error(429, LOGIN_LOCKED, f"账号已锁定，请 {remain} 秒后再试")  # 429 LOGIN_LOCKED（E2）
    user = authenticate(username, req.password or "")  # 校验口令（PBKDF2）
    if user is None:  # 用户名或口令错误（统一提示，不区分）
        locked_for = register_login_failure(username)  # 记录失败（达到上限则触发锁定）
        if locked_for:  # 刚刚触发锁定
            raise http_error(429, LOGIN_LOCKED, f"连续失败次数过多，账号锁定 {locked_for} 秒")  # 429（E2）
        raise http_error(401, LOGIN_FAILED, "用户名或密码错误")  # 401 LOGIN_FAILED（E2）
    reset_login_failures(username)  # 登录成功：失败计数清零
    token, expires_in = create_token(user.user_id)  # 签发 JWT（只含 user_id）
    return {  # 返回给前端
        "token": token,  # access token
        "token_type": "bearer",  # 类型
        "expires_in": expires_in,  # 有效秒数
        "user": {"user_id": user.user_id, "name": user.name, "department": user.department, "roles": user.roles},  # 用户信息
    }


# ==================== 会话与问答 ====================
@app.post("/session")  # 创建会话（服务端生成 session_id 并绑定当前用户）
async def create_session(user=Depends(get_current_user)) -> dict[str, str]:  # 需登录
    try:  # 写入 Mongo sessions 集合
        session_id = get_chat_store().create_session(user.user_id)  # 生成并绑定
    except Exception as exc:  # Mongo 不可用
        raise http_error(503, RETRIEVAL_UNAVAILABLE, f"会话服务暂不可用：{exc}") from exc  # 503
    return {"session_id": session_id}  # 返回会话 ID


@app.post("/query", status_code=202)  # 提交问题（后台任务执行工作流；SSE 通过 /stream 获取）
async def query(req: QueryRequest, bg_task: BackgroundTasks, user=Depends(get_current_user)) -> dict[str, str]:  # 需登录
    session_id = (req.session_id or "").strip()  # 会话 ID
    question = (req.question or "").strip()  # 去除首尾空白的问题
    if not session_id or not question or len(question) > app_config.max_question_chars:  # 入参校验（E3）
        raise http_error(400, INPUT_INVALID, f"问题不能为空且不超过 {app_config.max_question_chars} 字")  # 400
    require_session_owner(session_id, user)  # 校验 session 归属（403）
    if session_id in _active_sessions:  # 同一 session 已有进行中请求（E13）
        raise http_error(429, SESSION_BUSY, "上一条回答生成中，请稍候")  # 429
    _active_sessions.add(session_id)  # 占用会话（单并发）
    create_sse_queue(session_id)  # 创建该会话的 SSE 队列（覆盖旧队列）
    run_id = new_run_id()  # 本次问答追踪 ID
    bg_task.add_task(_run_query_task, user, session_id, question, run_id)  # 后台执行工作流
    return {"session_id": session_id, "run_id": run_id}  # 202 已受理


def _run_query_task(user, session_id: str, question: str, run_id: str) -> None:  # 后台任务：加载历史 → 跑工作流 → 推送事件 → 落历史
    store = get_chat_store()  # 会话/历史存储
    history: list = []  # 多轮历史（仅用于指代改写）
    if app_config.enable_history:  # 启用多轮时读取
        try:  # Mongo 不可用按 E12 降级为单轮
            history = store.get_recent_messages(user.user_id, session_id, limit=app_config.history_window)  # 最近 N 条（不含本轮问题）
        except Exception:  # E12：历史读取失败
            history = []  # 降级单轮
    try:  # 保存本轮用户问题（失败不影响问答）
        store.save_user_message(user.user_id, session_id, question)  # 写入 chat_messages
    except Exception:  # 忽略 Mongo 异常
        pass  # 继续问答

    def emit(event: str, data: dict) -> None:  # 流式事件回调：写入该 session 的 SSE 队列
        push_to_session(session_id, event, data)  # 前端从 /stream/{session_id} 读取

    try:  # ===== 执行 LangGraph 工作流 =====
        final = run_query(  # 运行完整查询链
            user, question, session_id=session_id, history=history,  # 输入
            emit=emit, is_stream=True, run_id=run_id,  # 流式回调与追踪 ID
        )
    except KBError as exc:  # 业务错误（E7/E10 等）：发 ERROR 事件
        push_to_session(session_id, SSE_ERROR, {  # 推送 ERROR 负载（SPEC §4.2）
            "run_id": run_id, "code": exc.code, "message": exc.message,  # 错误码与消息
            "partial_answer": str(exc.detail.get("partial_answer", "")), "timings": {},  # 已输出部分（E10）
        })
        _active_sessions.discard(session_id)  # 释放会话
        return  # 结束任务
    except Exception as exc:  # 未预期异常：统一按系统错误处理
        push_to_session(session_id, SSE_ERROR, {"run_id": run_id, "code": RETRIEVAL_UNAVAILABLE, "message": f"服务内部错误：{exc}", "partial_answer": "", "timings": {}})  # ERROR
        _active_sessions.discard(session_id)  # 释放会话
        return  # 结束任务

    # ===== 正常结束：推送 FINAL（权威输出）=====
    status = final.get("generation_status") or STATUS_FALLBACK  # answered / fallback
    answer = str(final.get("answer") or "")  # 最终答案文本（FINAL.answer 为权威）
    citations = list(final.get("citations") or [])  # 有效引用列表
    timings = dict(final.get("timings") or {})  # 各节点耗时
    push_to_session(session_id, SSE_FINAL, {  # 推送 FINAL
        "run_id": run_id, "session_id": session_id, "status": status,  # 基本字段
        "answer": answer, "citations": citations, "timings": timings,  # 权威答案 / 引用 / 耗时
    })
    try:  # 保存助手最终答复（含引用）；失败不影响响应
        store.save_assistant_message(user.user_id, session_id, answer, citations=citations, rewritten_query=str(final.get("rewritten_query") or ""))  # 写入历史
    except Exception:  # 忽略 Mongo 异常
        pass  # 结束
    finally:  # 无论历史是否落库成功都释放会话
        _active_sessions.discard(session_id)  # 释放会话占用


@app.get("/stream/{session_id}")  # SSE 流（需登录 + session 归属）
async def stream(session_id: str, request: Request, user=Depends(get_current_user)) -> StreamingResponse:  # 返回 text/event-stream
    require_session_owner(session_id, user)  # 403 防冒用
    return StreamingResponse(  # 复用骨架的 SSE 生成器
        sse_generator(session_id, request),  # 从该 session 的队列读取事件
        media_type="text/event-stream",  # SSE 类型
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},  # 关闭缓冲
    )


@app.get("/history/{session_id}")  # 会话历史（需登录 + session 归属）
async def history(session_id: str, limit: int = Query(default=50, ge=1, le=200), user=Depends(get_current_user)) -> dict[str, Any]:  # 返回消息列表
    require_session_owner(session_id, user)  # 归属校验
    try:  # 读取历史消息
        store = get_chat_store()  # 历史存储
        turns = store.get_recent_messages(user.user_id, session_id, limit=limit)  # 最近 limit 条（时间正序）
    except Exception as exc:  # Mongo 不可用
        raise http_error(503, RETRIEVAL_UNAVAILABLE, f"会话服务暂不可用：{exc}") from exc  # 503
    return {"session_id": session_id, "messages": [{"role": t.role, "text": t.text} for t in turns]}  # 返回消息


# ==================== 原 PDF 访问（鉴权 + 短期 ticket） ====================
@app.post("/files/{doc_id}/ticket")  # 签发短期文件 ticket（浏览器打开 PDF 用；需登录 + 文档 ACL；历史版本另需历史权限）
async def file_ticket(doc_id: str, version: Optional[str] = Query(default=None), user=Depends(get_current_user)) -> dict[str, Any]:  # 返回带 ticket 的 URL
    meta = _get_doc_meta_or_raise(doc_id, user, version=version)  # 查 manifest + 文档 ACL + 历史版本权限（404/403）
    ticket, ttl = create_file_ticket(user.user_id, meta.doc_id)  # 生成 300s 短期签名（绑定 user+doc）
    suffix = f"&version={meta.version}" if version is not None else ""  # 历史版本时带版本号
    return {"url": f"/files/{doc_id}?ticket={ticket}{suffix}", "expires_in": ttl}  # 返回 URL 与有效期


@app.get("/files/{doc_id}")  # 原 PDF 预览 / 下载（ticket 或 Bearer，需文档 ACL；历史版本需历史权限）
async def get_file(doc_id: str, ticket: Optional[str] = Query(default=None), version: Optional[str] = Query(default=None), authorization: Optional[str] = Header(default=None)):  # 返回 PDF 流
    user = None  # 解析当前用户
    if ticket:  # 优先用 ticket
        verified = verify_file_ticket(ticket)  # 校验签名与过期
        if not verified or verified[1] != doc_id:  # 无效或文档不匹配
            raise http_error(401, AUTH_REQUIRED, "文件凭证无效或已过期")  # 401
        user = user_from_token(create_token(verified[0])[0])  # 以 ticket 中的 user_id 还原用户（重新实时读取用户表）
    else:  # 没有 ticket 时用 Bearer token
        token = bearer_from_header(authorization)  # 取 token
        if not token:  # 未携带
            raise http_error(401, AUTH_REQUIRED, "未登录或缺少 Bearer token")  # 401
        user = user_from_token(token)  # 解析用户
    meta = _get_doc_meta_or_raise(doc_id, user, version=version)  # 查 manifest + 文档 ACL + 历史版本权限
    path = Path(meta.file_path)  # 原 PDF 路径
    if not path.exists():  # 文件不存在
        raise http_error(404, FILE_NOT_FOUND, "文件不存在")  # 404（不泄露存在性）
    return FileResponse(str(path), media_type="application/pdf", filename=path.name)  # 返回 PDF 字节流


def _get_doc_meta_or_raise(doc_id: str, user, version: Optional[str] = None) -> Any:  # 取文档元数据并校验 ACL / 历史权限（404/403）
    try:  # manifest 读取（全部版本）
        metas = load_doc_metas()  # 含现行与作废条目
    except Exception:  # manifest 异常
        metas = []  # 按不存在处理
    if version is not None:  # 指定版本（包含历史版本 / 当前版本）
        meta = next((m for m in metas if m.doc_id == doc_id and m.version == str(version).strip()), None)  # 精确匹配 doc_id + version
    else:  # 未指定版本：取现行版
        meta = next((m for m in metas if m.doc_id == doc_id and m.status == DOC_STATUS_CURRENT), None)  # 现行版本
    if meta is None:  # 不存在
        raise http_error(404, FILE_NOT_FOUND, "文件不存在")  # 404
    if not can_access(meta.allowed_roles, meta.allowed_departments, user):  # 文档级 ACL（E19）
        raise http_error(403, AUTH_FORBIDDEN, "无权访问该文档")  # 403（不泄露存在性）
    if meta.status == DOC_STATUS_RETIRED and not can_view_history(user):  # 历史版本（作废）另需历史查看权限
        raise http_error(403, HISTORY_FORBIDDEN, "当前账号无权查看历史版本")  # 403（E21）
    return meta  # 返回 DocMeta


# ==================== 文档上传与审核管理（PRD v0.17） ====================
def _kb_error_to_http(exc: KBError) -> Any:  # 把上传/审核业务错误映射为 HTTP 状态码
    if exc.code in (UPLOAD_FORBIDDEN, REVIEW_FORBIDDEN):  # 无权限
        return http_error(403, exc.code, exc.message)  # 403
    if exc.code in (VERSION_CONFLICT, VERSION_TOO_LOW, PENDING_EXISTS):  # 版本/待审核冲突
        return http_error(409, exc.code, exc.message)  # 409
    if exc.code == UPLOAD_NOT_FOUND:  # 记录不存在
        return http_error(404, exc.code, exc.message)  # 404
    return http_error(400, exc.code, exc.message)  # 其余按 400


@app.post("/uploads/preview")  # 上传前预览：自动提取 doc_id / 版本号 / 标题 / 生效日期候选（不写盘）
async def upload_preview(file: UploadFile = File(...), user=Depends(get_current_user)) -> dict[str, Any]:  # 返回候选与提示
    data = await file.read()  # 读取上传字节
    try:  # 调用版本候选提取
        return upload_manager.preview_upload(file.filename or "", data, user)  # 识别封面/文件名/标题匹配
    except KBError as exc:  # 业务错误
        raise _kb_error_to_http(exc) from exc  # 映射 HTTP


@app.post("/uploads")  # 上传文档/新版本 → 生成待审核记录（需登录 + 上传角色 + 本部门）
async def upload_document(  # multipart 表单上传
    file: UploadFile = File(...),  # PDF 文件
    doc_id: Optional[str] = Form(default=None),  # 可选：文档编号（文件名识别失败时补填）
    version: Optional[str] = Form(default=None),  # 可选：版本号（必须非空，可来自文件名或表单）
    title: Optional[str] = Form(default=None),  # 新文档标题
    category: Optional[str] = Form(default=None),  # 新文档类别 sop/fault/regulation
    allowed_roles: Optional[str] = Form(default=None),  # 新文档角色 ACL（逗号分隔，全员可读填 ALL）
    allowed_departments: Optional[str] = Form(default=None),  # 新文档部门 ACL（逗号分隔，可空）
    equipment_model: Optional[str] = Form(default=None),  # 新文档设备型号（逗号分隔，可空）
    effective_date: Optional[str] = Form(default=None),  # 生效日期 YYYY-MM-DD（默认当天）
    user=Depends(get_current_user),  # 登录用户（上传人）
) -> dict[str, Any]:  # 返回待审核记录摘要
    data = await file.read()  # 读取上传字节
    form = {"doc_id": doc_id, "version": version, "title": title, "category": category, "allowed_roles": allowed_roles, "allowed_departments": allowed_departments, "equipment_model": equipment_model, "effective_date": effective_date}  # 表单字段
    try:  # 调用上传管理
        rec = upload_manager.submit_upload(file.filename or "", data, user, form)  # 生成待审核记录 / 幂等跳过
    except KBError as exc:  # 业务错误
        raise _kb_error_to_http(exc) from exc  # 映射 HTTP
    if rec.get("status") == "already_exists":  # 同版本同内容：幂等跳过
        return rec  # 直接返回（不新建待审核）
    return {"upload_id": rec["upload_id"], "doc_id": rec["doc_id"], "version": rec["version"], "status": rec["status"], "department": rec["department"], "is_new_doc": rec["is_new_doc"]}  # 摘要


@app.get("/reviews/pending")  # 本部门待审核列表（仅同部门 DEPT_HEAD，且排除本人上传）
async def reviews_pending(user=Depends(get_current_user)) -> dict[str, Any]:  # 返回待审核列表
    try:  # 调用审核列表
        items = upload_manager.list_pending_reviews(user)  # 仅本部门、排除本人上传
    except KBError as exc:  # 无审核权限
        raise _kb_error_to_http(exc) from exc  # 403
    return {"items": items}  # 返回列表


@app.post("/reviews/{upload_id}/approve")  # 审核通过并发布（同部门 DEPT_HEAD 且上传人≠审核人）
async def review_approve(upload_id: str, user=Depends(get_current_user)) -> dict[str, Any]:  # 返回发布结果
    try:  # 执行审核通过
        return upload_manager.review_upload(upload_id, user, "approve")  # 更新 manifest + 入库
    except KBError as exc:  # 业务错误
        raise _kb_error_to_http(exc) from exc  # 映射 HTTP


@app.post("/reviews/{upload_id}/reject")  # 驳回待审核文档
async def review_reject(upload_id: str, req: RejectRequest, user=Depends(get_current_user)) -> dict[str, Any]:  # 返回驳回结果
    try:  # 执行驳回
        return upload_manager.review_upload(upload_id, user, "reject", reason=req.reason or "")  # 记录驳回原因
    except KBError as exc:  # 业务错误
        raise _kb_error_to_http(exc) from exc  # 映射 HTTP


if __name__ == "__main__":  # 本地开发直接运行
    uvicorn.run(app, host="0.0.0.0", port=8001)  # 监听 8001
