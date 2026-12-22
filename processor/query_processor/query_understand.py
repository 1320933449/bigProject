"""查询理解（query_understand.py，a_node 核心逻辑，SPEC §5.4.1 / E4 / E5）。

输入：question、history（最近 N 条，仅用于指代）、known_models（归一化后的 manifest 现行型号集合）。
输出：QueryUnderstanding{rewritten_query, equipment_models, model_explicit, model_status, filter_models, degraded}。
规则：
- LLM 失败/超时/非法 JSON → rewritten_query=question, model_status="none", degraded=True（E4）；
- 明确提到型号但归一化后无一条命中 manifest 机型 → model_status="absent"（不检索，直接兜底 E5）；
- 命中 → filter_models 为 manifest 中的原始型号值（匹配 Milvus/VectorDB 里的 equipment_model 数组）。
"""
from __future__ import annotations  # 延迟类型解析

import json  # 解析 LLM 返回 JSON
import re  # 历史意图关键词识别

from langchain_core.messages import HumanMessage, SystemMessage  # 消息结构

from config.app_config import app_config  # 超时等配置
from processor.common.schemas import QueryUnderstanding, Turn  # 数据结构
from processor.query_processor.prompt.query_understand import (  # 提示词
    QUERY_UNDERSTAND_SYSTEM_PROMPT, QUERY_UNDERSTAND_USER_TEMPLATE,
)
from processor.import_processor.validators.manifest_validator import current_docs, normalize_model  # manifest 与归一化
from utils.llm_utils import get_llm_client  # LLM 客户端


_HISTORY_INTENT_RE = re.compile(  # 历史版本意图关键词（问题自动识别，PRD v0.17 §5.2.8）
    r"(旧版|旧版本|老版本|历史版本|历史资料|上一版|上一版本|之前版本|以前版本|以前的|以前怎么|原来版本|原版本|旧规定|旧制度|作废版|已作废|作废版本)"
)  # 仅匹配明确的历史版本意图词，避免把普通现行版问题误判为历史


def detect_history_intent(text: str) -> bool:  # 基于关键词判断是否历史版本意图
    return bool(_HISTORY_INTENT_RE.search(str(text or "")))  # 命中任一关键词即视为历史意图


def _model_alias_map() -> dict[str, set[str]]:  # 归一化型号 → manifest 原始型号集合
    alias: dict[str, set[str]] = {}  # 结果映射
    try:  # manifest 读取异常时降级为空映射（不影响主流程）
        docs = current_docs()  # 只读现行版
    except Exception:  # manifest 异常
        docs = []  # 空
    for meta in docs:  # 遍历文档
        for name in meta.equipment_model:  # 每个型号
            alias.setdefault(normalize_model(name), set()).add(name)  # 归一化后归组
    return alias  # 返回映射


def _extract_json(text: str) -> dict:  # 从 LLM 文本中稳健提取 JSON 对象
    s = (text or "").strip()  # 去空白
    if s.startswith("```"):  # 去掉 Markdown 代码块围栏
        s = s.strip("`")  # 去反引号
        s = s.split("\n", 1)[1] if "\n" in s else s  # 去掉语言标记行
    start, end = s.find("{"), s.rfind("}")  # 取最外层花括号区间
    if start < 0 or end < start:  # 没有 JSON 对象
        raise ValueError("响应中未找到 JSON 对象")  # 抛错走上层降级
    return json.loads(s[start:end + 1])  # 解析 JSON


def understand_query(  # 查询理解入口
    question: str,  # 用户原始问题
    history: list[Turn] | None = None,  # 历史消息（Turn 列表或 dict 列表）
    known_models: set[str] | None = None,  # 归一化后的已知型号集合（可传 None）
) -> QueryUnderstanding:  # 返回查询理解结果
    alias = _model_alias_map()  # 归一化 → 原始型号映射
    hist = history or []  # 历史列表（可空）
    history_lines: list[str] = []  # 历史文本行
    for turn in hist:  # 兼容 Turn 对象与 dict
        role = getattr(turn, "role", None) or (turn.get("role") if isinstance(turn, dict) else "")  # 角色
        text = getattr(turn, "text", None) or (turn.get("text") if isinstance(turn, dict) else "")  # 文本
        if text:  # 只保留有文本的
            history_lines.append(f"{'用户' if role == 'user' else '助手'}: {text}")  # 拼成可读行
    history_text = "\n".join(history_lines) if history_lines else "（无历史对话）"  # 空历史占位
    known_text = "、".join(sorted(known_models or set(alias.keys()))) or "（无）"  # 已知型号展示文本

    # ===== 调用 LLM（低温度、JSON 模式、1.5s 超时）；任何失败按 E4 降级 =====
    try:  # 捕获所有异常
        llm = get_llm_client(json_mode=True, timeout=app_config.rewrite_timeout, max_retries=0)  # JSON 模式客户端
        messages = [  # 组装消息
            SystemMessage(content=QUERY_UNDERSTAND_SYSTEM_PROMPT.format(known_models_text=known_text)),  # 系统提示
            HumanMessage(content=QUERY_UNDERSTAND_USER_TEMPLATE.format(history_text=history_text, question=question)),  # 用户提示
        ]
        content = llm.invoke(messages).content  # 同步调用（带超时）
        data = _extract_json(content if isinstance(content, str) else str(content))  # 解析 JSON
        rewritten = str(data.get("rewritten_query") or "").strip() or question  # 改写结果（空则用原问题）
        raw_models = data.get("equipment_models") or []  # 提取的型号列表
        raw_models = [str(m).strip() for m in raw_models if str(m).strip()]  # 清洗
        explicit = bool(data.get("model_explicit", bool(raw_models)))  # 是否明确提到型号
        history_intent = bool(data.get("history_intent")) or detect_history_intent(question) or detect_history_intent(rewritten)  # LLM 标记或关键词命中
    except Exception:  # E4：失败/超时/非法 JSON
        return QueryUnderstanding(  # 返回降级结果
            rewritten_query=question,  # 回退原问题
            equipment_models=[],  # 不提取型号
            model_explicit=False,  # 不认为明确提到型号
            model_status="none",  # 不做型号过滤
            filter_models=[],  # 无过滤型号
            degraded=True,  # 标记降级
            history_intent=detect_history_intent(question),  # 降级时仍用关键词识别历史意图
        )

    # ===== 型号与 manifest 对齐（匹配 → matched；明确提到但无命中 → absent）=====
    matched: set[str] = set()  # 命中的 manifest 原始型号
    unknown: list[str] = []  # 未命中的型号
    for m in raw_models:  # 逐个提取出的型号
        originals = alias.get(normalize_model(m))  # 归一化后查映射
        if originals:  # 命中
            matched.update(originals)  # 收集原始型号
        else:  # 未命中
            unknown.append(m)  # 记录
    if matched:  # 有命中
        status = "matched"  # 型号已匹配
    elif explicit and (raw_models or unknown):  # 明确提到具体型号但库里没有
        status = "absent"  # 型号缺失 → E5 兜底
    else:  # 未提型号
        status = "none"  # 不做过滤
    return QueryUnderstanding(  # 返回正常结果
        rewritten_query=rewritten,  # 改写后查询
        equipment_models=raw_models,  # LLM 提取的原始型号列表
        model_explicit=explicit,  # 是否明确提到
        model_status=status,  # none / matched / absent
        filter_models=sorted(matched),  # 命中 manifest 的原始型号（过滤用）
        degraded=False,  # 未降级
        history_intent=history_intent,  # 是否历史版本意图
    )


__all__ = ["understand_query"]  # 对外导出
