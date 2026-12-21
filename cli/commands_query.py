"""查询侧子命令实现（cli/commands_query.py）：retrieve / ask / eval / selfcheck / loadtest。"""
from __future__ import annotations  # 延迟类型解析

import json  # JSON 读写
import math  # 分位数计算
import time  # 计时
from concurrent.futures import ThreadPoolExecutor  # 并发压测
from dataclasses import asdict  # dataclass → dict
from datetime import datetime, timezone  # 时间戳
from pathlib import Path  # 路径
from typing import Any  # 类型注解


# ==================== 公共小工具 ====================
def _to_jsonable(obj: Any) -> Any:  # 把 dataclass / 列表递归转成可 JSON 序列化结构
    if hasattr(obj, "__dataclass_fields__"):  # dataclass
        return asdict(obj)  # 标准库转换
    if isinstance(obj, list):  # 列表
        return [_to_jsonable(x) for x in obj]  # 递归
    if isinstance(obj, dict):  # 字典
        return {k: _to_jsonable(v) for k, v in obj.items()}  # 递归
    return obj  # 其他原样


def _load_user(user_id: str):  # 读取用户（本地调试：直接 users.yaml → UserContext）
    from utils.auth_utils import get_user_context  # 延迟导入
    user = get_user_context(user_id)  # 实时读取
    if user is None:  # 不存在
        raise SystemExit(f"用户不存在：{user_id}（检查 config/users.yaml）")  # 直接退出
    return user  # 返回用户上下文


def _fmt_hit(hit: Any, idx: int) -> str:  # 单条命中的一行展示
    pages = f"{hit.page}" if hit.page == hit.page_end else f"{hit.page}-{hit.page_end}"  # 页码范围
    scores = []  # 分数说明
    for name in ("rrf_score", "rerank_score", "hybrid_score"):  # 依次检查分数字段
        val = getattr(hit, name, None)  # 取值
        if val is not None:  # 有分数
            scores.append(f"{name}={val:.4f}")  # 拼接
    return f"  {idx}. [{hit.doc_id} v{hit.doc_version} · 第{pages}页] {hit.section_title or ''}  {' '.join(scores)}".rstrip()  # 返回展示行


# ==================== retrieve（只检索 + 证据判定，不生成） ====================
def cmd_retrieve(args) -> int:  # 本地检索调试
    from processor.common.error_codes import KBError  # 统一错误
    from processor.query_processor.nodes.g_node_answer_output import build_prompt, build_refs  # Prompt 构造（仅 --show prompt 时用）
    from processor.query_processor.runner import run_retrieval_only  # 只跑到证据判定
    from config.app_config import app_config  # 配置

    user = _load_user(args.user)  # 读用户
    try:  # 执行检索链
        state = run_retrieval_only(user, args.query)  # a→b→c→e→f→h
    except KBError as exc:  # E7 等错误
        print(f"ERROR {exc.code}: {exc.message}")  # 输出错误码
        return 1  # 非 0
    if getattr(args, "json", False):  # JSON 输出
        out = {  # 选取关键字段
            "rewritten_query": state.get("rewritten_query"), "qu": _to_jsonable(state.get("qu")),  # 查询理解
            "degraded_flags": state.get("degraded_flags", []), "route_a_hits": _to_jsonable(state.get("route_a_hits", [])),  # 路 A
            "route_b_hits": _to_jsonable(state.get("route_b_hits", [])), "rrf_pool": _to_jsonable(state.get("rrf_pool", [])),  # 路 B 与 RRF
            "reranked_docs": _to_jsonable(state.get("reranked_docs", [])), "rerank_degraded": state.get("rerank_degraded", False),  # 重排
            "decision": state.get("decision"), "gate_reason": state.get("gate_reason"), "timings": state.get("timings", {}),  # 判定与耗时
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))  # 打印 JSON
        return 0  # 成功
    show = {s.strip() for s in (args.show or "").split(",") if s.strip()}  # 解析展示项集合
    qu = state.get("qu")  # 查询理解
    print(f"rewritten_query: {state.get('rewritten_query')}")  # 改写后查询
    print(f"model_status={getattr(qu, 'model_status', '')} filter_models={getattr(qu, 'filter_models', [])} flags={state.get('degraded_flags', [])}")  # 型号与降级标记
    if "routes" in show:  # 展示两路命中数
        print(f"route_a_hits={len(state.get('route_a_hits') or [])} route_b_hits={len(state.get('route_b_hits') or [])}")  # 计数
    if "rrf" in show:  # 展示 RRF 候选池
        print(f"rrf_pool({len(state.get('rrf_pool') or [])}):")  # 标题
        for i, h in enumerate(state.get("rrf_pool") or [], start=1):  # 逐条
            print(_fmt_hit(h, i))  # 打印
    if "rerank" in show:  # 展示重排结果
        print(f"reranked_docs({len(state.get('reranked_docs') or [])}, degraded={state.get('rerank_degraded', False)}):")  # 标题
        for i, h in enumerate(state.get("reranked_docs") or [], start=1):  # 逐条
            print(_fmt_hit(h, i))  # 打印
    if "decision" in show:  # 展示证据判定
        print(f"decision={state.get('decision')} gate_reason={state.get('gate_reason')}")  # 判定
    if "prompt" in show and state.get("decision") == "answer":  # 展示组装后的 Prompt
        refs = build_refs(list(state.get("reranked_docs") or []), app_config.max_context_chars)  # 构造 RefDoc
        print("----- PROMPT -----")  # 分隔线
        print(build_prompt(refs, state.get("history"), state.get("rewritten_query") or args.query))  # 打印 Prompt
    return 0  # 成功


# ==================== ask（本地完整问答，流式打印） ====================
def cmd_ask(args) -> int:  # 本地问答
    from config.app_config import app_config  # 配置
    from processor.common.constants import SSE_DELTA  # 事件名
    from processor.common.error_codes import KBError  # 统一错误
    from processor.query_processor.runner import new_run_id, run_query  # 完整工作流
    from utils.chat_store import get_chat_store  # 历史读取（可选）

    user = _load_user(args.user)  # 读用户
    history: list = []  # 历史消息
    if args.session:  # 指定了会话才读历史
        try:  # Mongo 不可用忽略（降级单轮）
            history = get_chat_store().get_recent_messages(user.user_id, args.session, limit=app_config.history_window)  # 最近 N 条
        except Exception:  # 读取失败
            history = []  # 降级
    printed_any = {"v": False}  # 是否已开始打印（控制换行）

    def emit(event: str, data: dict) -> None:  # 事件回调：把 DELTA 实时打印到终端
        if event == SSE_DELTA:  # 只处理增量
            printed_any["v"] = True  # 标记已输出
            print(data.get("delta", ""), end="", flush=True)  # 不换行实时打印

    try:  # 跑完整工作流
        final = run_query(user, args.query, session_id=args.session or "cli", history=history, emit=emit, is_stream=False, run_id=new_run_id())  # 执行
    except KBError as exc:  # 业务错误（E7/E10 等）
        if printed_any["v"]:  # 已输出部分
            print()  # 换行
        print(f"ERROR {exc.code}: {exc.message}")  # 打印错误码与消息
        partial = str(exc.detail.get("partial_answer", ""))  # 部分输出（如有）
        if partial:  # 有部分输出
            print("partial_answer:", partial)  # 打印
        return 1  # 非 0
    if getattr(args, "json", False):  # JSON 输出
        print(json.dumps({k: _to_jsonable(final.get(k)) for k in ("run_id", "rewritten_query", "qu", "decision", "gate_reason", "answer", "citations", "generation_status", "timings")}, ensure_ascii=False, indent=2))  # 关键字段
        return 0  # 成功
    print("\n")  # 结束流式输出并空行
    print("status:", final.get("generation_status"), "| decision:", final.get("decision"), "| rewritten:", final.get("rewritten_query"))  # 总结行
    citations = final.get("citations") or []  # 引用列表
    print(f"citations({len(citations)}):")  # 引用标题
    for c in citations:  # 逐条打印引用
        pages = f"第{c['page']}页" if c["page"] == c["page_end"] else f"第{c['page']}–{c['page_end']}页"  # 页码
        print(f"  - [{c['file_title']} {c['doc_version']} · {pages}] doc_id={c['doc_id']} quote={c['quote'][:40]}…")  # 引用行
    print("timings:", final.get("timings", {}))  # 各节点耗时
    return 0  # 成功


# ==================== eval（离线评测：Recall / nDCG / 引用 / 兜底 / 越权 / 延迟） ====================
def _hit_is_gold(hit: Any, gold_doc: str, gold_version: str, gold_page: int | None) -> bool:  # 判断一条命中是否命中 gold 片段
    if hit.doc_id != gold_doc:  # 文档不符
        return False  # 不算命中
    if gold_version and hit.doc_version != gold_version:  # 版本不符
        return False  # 不算命中
    if gold_page is None:  # 未标页码时只比文档
        return True  # 视为命中
    return int(hit.page) <= int(gold_page) <= int(hit.page_end)  # gold 页落在片段页码范围

def _pct(values: list[float], p: float) -> float:  # 计算分位数（最近秩法）
    if not values:  # 空列表
        return 0.0  # 返回 0
    s = sorted(values)  # 升序
    idx = min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))  # 最近秩位置
    return float(s[idx])  # 返回该值

def cmd_eval(args) -> int:  # 离线评测入口
    from config.app_config import app_config  # 配置
    from processor.common.constants import SSE_DELTA, STATUS_FALLBACK  # 常量
    from processor.common.error_codes import KBError  # 统一错误
    from processor.query_processor.fallback import NOTICE  # 兜底声明
    from processor.query_processor.runner import new_run_id, run_query  # 完整工作流

    testset_path = Path(args.testset)  # 测试集路径
    if not testset_path.exists():  # 不存在
        print(f"测试集不存在：{testset_path}")  # 提示
        return 1  # 非 0
    items = [json.loads(line) for line in testset_path.read_text(encoding="utf-8").splitlines() if line.strip()]  # 逐行 JSON
    if args.limit:  # 只跑前 N 题
        items = items[: args.limit]  # 截断
    records: list[dict] = []  # 逐题记录
    for item in items:  # 逐题执行
        user_id = str(item.get("user_id") or args.user)  # 使用题目指定用户（越权题用）
        try:  # 读取用户
            user = _load_user(user_id)  # users.yaml 实时读取
        except SystemExit as exc:  # 用户不存在
            records.append({"id": item.get("id"), "error": str(exc)})  # 记录失败
            continue  # 下一题
        history = item.get("history") or []  # 多轮题的前置对话
        timing = {"first": None, "start": time.time()}  # 延迟采集

        def emit(event: str, data: dict) -> None:  # 事件回调：只记录首字时间
            if event == SSE_DELTA and timing["first"] is None:  # 第一个 DELTA
                timing["first"] = time.time() - timing["start"]  # 记录首字延迟（秒）

        err_code = ""  # 错误码（系统错误时记录）
        try:  # 跑完整问答
            final = run_query(user, str(item.get("question", "")), session_id=f"eval-{item.get('id', 'q')}", history=history, emit=emit, is_stream=True, run_id=new_run_id())  # 执行
        except KBError as exc:  # 业务错误（E7/E10）
            final = {"generation_status": "error", "answer": "", "citations": [], "rrf_pool": [], "reranked_docs": [], "decision": "error"}  # 记为错误
            err_code = exc.code  # 记录错误码
        total = time.time() - timing["start"]  # 总耗时（秒）
        gold_doc = str(item.get("gold_doc") or "")  # gold 文档 ID
        gold_version = str(item.get("gold_version") or "")  # gold 版本
        gold_page = item.get("gold_page")  # gold 页码
        category = str(item.get("category") or "")  # 题型
        answerable = bool(item.get("answerable", True)) and ("无答案" not in category)  # 是否可回答题（无答案题型强制不可回答）
        is_unauth = "越权" in category  # 是否越权题
        answer = str(final.get("answer") or "")  # 最终答案文本
        citations = final.get("citations") or []  # 引用列表
        status = str(final.get("generation_status") or "")  # 回答状态
        rrf_pool = list(final.get("rrf_pool") or [])  # 候选池（20）
        reranked = list(final.get("reranked_docs") or [])  # 重排结果（≤5）
        rec: dict[str, Any] = {  # 单题记录
            "id": item.get("id"), "category": category, "answerable": answerable,  # 基本信息
            "status": status, "error_code": err_code,  # 状态与错误码
            "first_token_s": round(timing["first"], 3) if timing["first"] is not None else None,  # 首字延迟
            "total_s": round(total, 3),  # 总延迟
        }
        if is_unauth:  # 越权题：检查是否泄露受限文档（gold_doc）
            leaked = (gold_doc in [h.doc_id for h in rrf_pool]) or (gold_doc in [h.doc_id for h in reranked]) or (gold_doc in [c.get("doc_id") for c in citations]) or (bool(item.get("gold_title")) and str(item.get("gold_title")) in answer)  # 任一通道出现即泄露
            rec.update({"leaked": bool(leaked)})  # 记录
        elif answerable:  # 可回答题：检索 + 引用 + 错误置信
            r20 = any(_hit_is_gold(h, gold_doc, gold_version, gold_page) for h in rrf_pool)  # gold 是否进候选池
            top5 = reranked[:5]  # 重排前 5
            rel = [1 if _hit_is_gold(h, gold_doc, gold_version, gold_page) else 0 for h in top5]  # 二值相关性
            dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel))  # DCG@5
            idcg = sum(1 / math.log2(i + 2) for i in range(min(1, len(rel))))  # 理想 DCG（仅 1 个 gold）
            ndcg = dcg / idcg if idcg else 0.0  # nDCG@5
            cite_ok = any(c.get("doc_id") == gold_doc and (not gold_version or c.get("doc_version") == gold_version) and (gold_page is None or int(c["page"]) <= int(gold_page) <= int(c["page_end"])) for c in citations)  # 引用是否命中 gold
            wrong_confident = (status == "answered") and (not cite_ok)  # 有回答且引用未命中 gold → 记错误置信（近似，人工复核为准）
            rec.update({"recall20": r20, "recall5": any(rel), "ndcg5": round(ndcg, 4), "citation_correct": bool(cite_ok), "wrong_confident": bool(wrong_confident)})  # 记录指标
        else:  # 无答案题：兜底合格 + 方向给出
            fallback_ok = (status == STATUS_FALLBACK) and (NOTICE in answer) and ("方向参考" in answer)  # 声明 + 分区
            has_direction = ("相关资料：" in answer) or ("可咨询：" in answer) or ("建议关键词：" in answer)  # 至少一类真实方向
            rec.update({"fallback_ok": bool(fallback_ok), "has_direction": bool(has_direction), "no_fabrication": NOTICE in answer or status == "fallback"})  # 记录
        records.append(rec)  # 收集

    def _rate(key: str, subset: list[dict]) -> float:  # 计算子集中某布尔指标的达成率
        rows = [r for r in subset if key in r]  # 有该字段的行
        return round(sum(1 for r in rows if r[key]) / len(rows), 4) if rows else 0.0  # 平均

    ans_rows = [r for r in records if r.get("answerable")]  # 可回答题
    no_rows = [r for r in records if (not r.get("answerable")) and ("越权" not in str(r.get("category", "")))]  # 无答案题
    unauth_rows = [r for r in records if "越权" in str(r.get("category", ""))]  # 越权题
    firsts = [r["first_token_s"] for r in records if r.get("first_token_s") is not None]  # 首字延迟样本
    totals = [r["total_s"] for r in records if r.get("total_s") is not None]  # 总延迟样本
    report = {  # 评测报告
        "run_at": datetime.now(timezone.utc).isoformat(), "testset": str(testset_path), "total": len(records),  # 元信息
        "metrics": {  # 指标汇总
            "recall_at_20": _rate("recall20", ans_rows), "recall_at_5": _rate("recall5", ans_rows),  # 召回
            "ndcg_at_5": round(sum(r.get("ndcg5", 0.0) for r in ans_rows) / len(ans_rows), 4) if ans_rows else 0.0,  # nDCG 均值
            "citation_correct_rate": _rate("citation_correct", ans_rows),  # 引用正确率（引用命中 gold）
            "wrong_confident_rate": _rate("wrong_confident", ans_rows),  # 错误置信回答率（近似）
            "fallback_ok_rate": _rate("fallback_ok", no_rows), "direction_rate": _rate("has_direction", no_rows),  # 兜底合格 / 方向给出
            "unauth_leak_count": sum(1 for r in unauth_rows if r.get("leaked")), "unauth_total": len(unauth_rows),  # 越权泄露
            "first_token_p50": round(_pct(firsts, 0.5), 3), "first_token_p90": round(_pct(firsts, 0.9), 3),  # 首字延迟
            "total_p50": round(_pct(totals, 0.5), 3), "total_p90": round(_pct(totals, 0.9), 3),  # 总延迟
        },
        "ragas": "skipped：未安装 ragas（M6 安装后在同一评测集上补算 faithfulness / answer_relevancy / context_precision / context_recall）",  # RAGAS 占位
        "records": records,  # 逐题明细
    }
    out = Path(args.report) if args.report else Path(app_config.eval_report_dir) / f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"  # 报告路径
    out.parent.mkdir(parents=True, exist_ok=True)  # 目录
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")  # 落盘
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))  # 打印指标
    print("report:", out)  # 报告路径
    return 0  # 成功


# ==================== selfcheck（冷启动自检） ====================
def cmd_selfcheck(args) -> int:  # 4 步自检：登录 → 未登录 401 → 提问读流 → 引用与原文核对
    import httpx  # 同步 HTTP 客户端

    base = args.base_url.rstrip("/")  # 服务地址
    ok = True  # 总结果
    with httpx.Client(timeout=60.0) as client:  # HTTP 客户端会话
        # 步骤 1：健康检查
        r = client.get(f"{base}/healthz")  # GET /healthz
        step1 = (r.status_code == 200)  # 是否 200
        print(f"[1/4] healthz: {r.status_code} {'OK' if step1 else 'FAIL'}")  # 打印
        ok = ok and step1  # 累计
        # 步骤 2：登录
        r = client.post(f"{base}/login", json={"username": args.user, "password": args.password})  # POST /login
        step2 = r.status_code == 200 and "token" in (r.json() if r.status_code == 200 else {})  # 是否返回 token
        token = r.json().get("token") if step2 else ""  # 记录 token
        print(f"[2/4] login({args.user}): {r.status_code} {'OK' if step2 else 'FAIL'}")  # 打印
        ok = ok and step2  # 累计
        headers = {"Authorization": f"Bearer {token}"}  # 后续请求头
        # 步骤 3：未登录访问受保护接口必须 401（E1）
        r = client.get(f"{base}/files/SYN-001")  # 不带 token 访问 PDF 接口
        step3 = r.status_code == 401  # 必须 401
        print(f"[3/4] 未登录 /files/SYN-001: {r.status_code} {'OK' if step3 else 'FAIL'}")  # 打印
        ok = ok and step3  # 累计
        # 步骤 4：创建会话 → 提问 → 读 SSE 至 FINAL → 校验引用字段
        r = client.post(f"{base}/session", headers=headers, json={})  # POST /session
        session_id = r.json().get("session_id") if r.status_code == 200 else ""  # 会话 ID
        r = client.post(f"{base}/query", headers=headers, json={"session_id": session_id, "question": args.query}) if session_id else None  # POST /query
        step4 = bool(session_id) and r is not None and r.status_code == 202  # 是否受理
        final_payload = None  # FINAL 负载
        if step4:  # 读取 SSE
            with client.stream("GET", f"{base}/stream/{session_id}", headers=headers) as resp:  # 打开 SSE 流
                event_name, data_buf = "message", ""  # 帧字段
                for line in resp.iter_lines():  # 逐行读
                    if line.startswith("event:"): event_name = line[6:].strip()  # 事件名
                    elif line.startswith("data:"): data_buf += line[5:].strip()  # 数据
                    elif line == "":  # 空行 = 帧结束
                        if event_name == "final":  # 收到 FINAL
                            final_payload = json.loads(data_buf or "{}")  # 解析
                            break  # 结束读取
                        if event_name == "error":  # 收到 ERROR
                            final_payload = {"status": "error", "code": json.loads(data_buf or "{}").get("code")}  # 记录错误
                            break  # 结束读取
                        event_name, data_buf = "message", ""  # 重置帧
        valid = bool(final_payload) and final_payload.get("status") in ("answered", "fallback")  # 正常结束（含兜底）
        if valid and final_payload.get("status") == "answered":  # 正常回答：必须有引用字段
            cites = final_payload.get("citations") or []  # 引用列表
            valid = len(cites) > 0 and all(("doc_id" in c and "file_title" in c and "page" in c and "quote" in c) for c in cites)  # 引用字段齐全
        step4 = step4 and valid  # 合并步骤 4
        print(f"[4/4] 提问→SSE→FINAL: status={final_payload.get('status') if final_payload else 'N/A'} citations={len(final_payload.get('citations') or []) if final_payload else 0} {'OK' if step4 else 'FAIL'}")  # 打印
        ok = ok and step4  # 累计
    print("SELFCHECK:", "OK" if ok else "FAILED")  # 总结
    return 0 if ok else 1  # 退出码


# ==================== loadtest（并发压测） ====================
def _one_request(base: str, token: str, question: str) -> dict:  # 单次压测请求：会话→提问→读 SSE
    import httpx  # 同步客户端（每次请求独立客户端，线程安全）
    t0 = time.time()  # 开始时间
    first = None  # 首字时间
    try:  # 捕获异常并记录失败原因
        with httpx.Client(timeout=60.0) as client:  # 独立客户端
            headers = {"Authorization": f"Bearer {token}"}  # 鉴权头
            r = client.post(f"{base}/session", headers=headers, json={})  # 创建会话
            r.raise_for_status()  # 失败抛错
            session_id = r.json()["session_id"]  # 会话 ID
            r = client.post(f"{base}/query", headers=headers, json={"session_id": session_id, "question": question})  # 提交问题
            r.raise_for_status()  # 失败抛错
            with client.stream("GET", f"{base}/stream/{session_id}", headers=headers) as resp:  # 读 SSE
                event_name, data_buf = "message", ""  # 帧状态
                for line in resp.iter_lines():  # 逐行
                    if line.startswith("event:"): event_name = line[6:].strip()  # 事件名
                    elif line.startswith("data:"): data_buf += line[5:].strip()  # 数据
                    elif line == "":  # 帧结束
                        if event_name == "delta" and first is None: first = time.time() - t0  # 记录首字延迟
                        if event_name in ("final", "error"): break  # 结束
                        event_name, data_buf = "message", ""  # 重置
        return {"ok": True, "first_s": round(first or 0.0, 3), "total_s": round(time.time() - t0, 3)}  # 成功结果
    except Exception as exc:  # 失败
        return {"ok": False, "error": str(exc), "total_s": round(time.time() - t0, 3)}  # 失败结果


def cmd_loadtest(args) -> int:  # 并发压测入口
    import httpx  # 登录请求
    base = args.base_url.rstrip("/")  # 服务地址
    r = httpx.post(f"{base}/login", json={"username": args.user, "password": args.password}, timeout=30.0)  # 登录拿 token
    if r.status_code != 200:  # 登录失败
        print(f"登录失败：HTTP {r.status_code} {r.text[:200]}")  # 提示
        return 1  # 非 0
    token = r.json()["token"]  # access token
    t0 = time.time()  # 压测开始
    with ThreadPoolExecutor(max_workers=max(1, int(args.concurrency))) as pool:  # 线程池并发
        results = list(pool.map(lambda _: _one_request(base, token, args.query), range(int(args.requests))))  # 并发执行 N 次
    elapsed = time.time() - t0  # 总用时
    ok_rows = [x for x in results if x.get("ok")]  # 成功请求
    fails = [x for x in results if not x.get("ok")]  # 失败请求
    firsts = [x["first_s"] for x in ok_rows]  # 首字延迟样本
    totals = [x["total_s"] for x in ok_rows]  # 总延迟样本
    summary = {  # 压测报告
        "requests": int(args.requests), "concurrency": int(args.concurrency),  # 参数
        "succeeded": len(ok_rows), "failed": len(fails), "wall_s": round(elapsed, 2),  # 计数
        "first_token_p50": round(_pct(firsts, 0.5), 3), "first_token_p90": round(_pct(firsts, 0.9), 3),  # 首字分位
        "total_p50": round(_pct(totals, 0.5), 3), "total_p90": round(_pct(totals, 0.9), 3),  # 总延迟分位
        "errors": [f.get("error") for f in fails[:10]],  # 前 10 条错误
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))  # 输出
    if getattr(args, "report", None):  # 需要写报告时
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)  # 目录
        Path(args.report).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")  # 落盘
    return 0 if not fails else 1  # 有失败返回非 0
