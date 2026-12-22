"""g_node：引用式流式生成（g_node_answer_output.py，F5 / SPEC §5.5 / E10 / E11）。

流程：
1) 用 reranked_docs 组装 RefDoc 列表与 Prompt（上下文预算 max_context_chars；只来自本轮检索片段）；
2) 调用混元 LLM 流式生成，逐段 emit DELTA；
3) 生成后做引用校验（无效引用移除；可回答题无任何有效引用 → 整段替换为兜底，E11：DELTA 不撤回，由服务层以 FINAL.status=fallback 下发兜底文本）；
4) 生成失败（首包前）重试 1 次；仍失败 → 抛 KBError(GEN_FAILED, detail={partial_answer})（服务层发 ERROR，E10）。
"""
from __future__ import annotations  # 延迟类型解析

from typing import Any  # 类型注解

from langchain_core.messages import HumanMessage  # 消息结构（单条用户提示足够）
from dataclasses import asdict  # Citation 转 dict

from config.app_config import app_config  # 上下文预算 / 首包超时
from processor.common.constants import STATUS_ANSWERED, STATUS_FALLBACK  # 输出状态
from processor.common.error_codes import GEN_FAILED, KBError  # 错误码
from processor.common.schemas import RefDoc, Turn  # 数据结构
from processor.import_processor.validators.manifest_validator import docs_index  # manifest 现行文档索引（兜底用）
from processor.query_processor.base import NodeBase, emit_delta  # 节点基类与 DELTA 输出
from processor.query_processor.citation import _page_text, verify_citations  # 引用校验
from processor.query_processor.fallback import NOTICE, build_fallback  # E11 整段替换为兜底
from processor.query_processor.prompt.answer_prompt import ANSWER_PROMPT  # 回答提示词
from utils.llm_utils import get_llm_client  # LLM 客户端


def build_refs(reranked_docs: list[Any], max_context_chars: int) -> list[RefDoc]:  # 把重排结果转成 RefDoc 列表（按上下文预算截断）
    refs: list[RefDoc] = []  # 结果列表
    used = 0  # 已用字符数
    for hit in reranked_docs:  # 逐条候选
        content = hit.content or ""  # 完整原文
        if refs and used + len(content) > max_context_chars:  # 超出预算（至少保留第一条）
            break  # 停止追加
        ref_no = len(refs) + 1  # 资料编号（从 1 起）
        refs.append(RefDoc(  # 构造参考资料
            ref_no=ref_no, doc_id=hit.doc_id, file_title=hit.file_title, doc_version=hit.doc_version,  # 标识字段
            page=hit.page, page_end=hit.page_end, section_title=hit.section_title,  # 页码与章节
            content=content, source_path=hit.source_path,  # 原文与路径
        ))
        used += len(content)  # 累计字符
    return refs  # 返回参考资料列表


def build_prompt(refs: list[RefDoc], history: list[Turn] | None, question: str) -> str:  # 组装最终 Prompt
    blocks: list[str] = []  # 参考资料块
    for r in refs:  # 每条资料一个块
        blocks.append(f"[资料{r.ref_no}] {r.file_title} | {r.doc_version} | {_page_text(r)} | {r.section_title}\n{r.content}")  # SPEC 规定格式
    context = "\n\n".join(blocks) if blocks else "（无参考资料）"  # 空则占位
    hist_lines: list[str] = []  # 历史行
    for t in history or []:  # 兼容 Turn / dict
        role = getattr(t, "role", None) or (t.get("role") if isinstance(t, dict) else "")  # 角色
        text = getattr(t, "text", None) or (t.get("text") if isinstance(t, dict) else "")  # 文本
        if text:  # 只收非空
            hist_lines.append(f"{'用户' if role == 'user' else '助手'}: {text}")  # 可读行
    history_text = "\n".join(hist_lines) if hist_lines else "（无）"  # 空历史占位
    return ANSWER_PROMPT.format(context=context, history=history_text, question=question)  # 填充模板


ARCHIVED_DISCLAIMER = "【已作废版本，仅供追溯，不得作为现行操作依据】"  # 历史版本回答首行声明（PRD v0.17 §5.2.8）


class NodeAnswerOutput(NodeBase):  # g_node 节点
    name = "g_node_answer_output"  # 节点名

    def process(self, state: dict[str, Any]) -> dict[str, Any]:  # 执行生成 + 引用校验
        cfg = app_config  # 配置别名
        reranked = list(state.get("reranked_docs") or [])  # 重排后的候选（证据判定后非空）
        refs = build_refs(reranked, cfg.max_context_chars)  # 组装参考资料
        if not refs:  # 理论不会走到（h_node 已拦截），兜底防御
            raise KBError(GEN_FAILED, "没有可用的参考资料，无法生成回答")  # 明确报错
        qu = state.get("qu")  # 查询理解
        question = (qu.rewritten_query if qu else "") or state.get("question", "")  # 生成使用改写后的完整问题
        prompt = build_prompt(refs, state.get("history"), question)  # 组装 Prompt
        archived_mode = str(state.get("retrieval_status") or "active") == "archived"  # 是否历史版本（已作废）查询
        if archived_mode:  # 历史版本查询：要求首行声明已作废、仅供追溯，并明确引用版本号
            prompt = ("【重要】本轮参考资料全部来自已作废的历史版本，仅供追溯，不得作为现行操作依据。回答第一行必须原样写出“" + ARCHIVED_DISCLAIMER + "”，每条结论后仍按 [文档名 版本 · 第X页] 引用。\n\n" + prompt)  # 追加历史模式约束
        full_text = ""  # 累计生成的完整文本
        if archived_mode:  # 历史模式：在流式开始前先输出“已作废”声明（FINAL.answer 中包含该声明）
            emit_delta(state, ARCHIVED_DISCLAIMER + "\n")  # 流式声明
            full_text = ARCHIVED_DISCLAIMER + "\n"  # 计入完整文本
        # ===== 调用 LLM 流式生成；首包前失败重试 1 次（E10）=====
        for attempt in range(2):  # 最多 2 次（首次 + 重试 1 次）
            full_text = (ARCHIVED_DISCLAIMER + "\n") if archived_mode else ""  # 每次重试重置累计（历史模式保留首行声明）
            try:  # 流式生成
                llm = get_llm_client(timeout=cfg.llm_first_token_timeout, max_retries=0)  # 带首包超时的客户端
                for chunk in llm.stream([HumanMessage(content=prompt)]):  # 逐块流式输出
                    delta = getattr(chunk, "content", "") or ""  # 本块增量文本
                    if delta:  # 有内容才发
                        full_text += delta  # 累加
                        emit_delta(state, delta)  # 发 SSE DELTA
                if not full_text.strip():  # 生成结果为空
                    raise KBError(GEN_FAILED, "生成结果为空")  # 视为失败（可重试 1 次）
                break  # 成功退出重试循环
            except Exception as exc:  # 生成失败
                if attempt == 0:  # 首次失败：重试 1 次
                    continue  # 进入第二次
                partial = full_text if full_text.strip() else ""  # 已输出的部分文本（可空）
                raise KBError(GEN_FAILED, f"生成服务暂时不可用：{exc}", detail={"partial_answer": partial}) from exc  # 抛 E10 错误

        # ===== 生成后引用校验（E11）=====
        check = verify_citations(full_text, refs)  # 解析并校验引用
        if (not check["citations"]) or (NOTICE in full_text):  # 没有有效引用，或模型自述“未找到确切依据” → 统一走兜底
            # 说明：模型声明无依据时即使带了引用也不作为回答（避免“无依据回答”被当成已作答）
            fb = build_fallback(  # 构造兜底输出（最终权威文本由服务层随 FINAL 下发）
                "no_evidence", qu, state.get("rrf_pool") or [], _safe_docs_index(), question=state.get("question", ""),  # 参数
            )
            return {  # 局部更新：以兜底文本作为最终 answer（前端按 FINAL.status=fallback 覆盖已渲染的 DELTA）
                "answer": fb.stream_text,  # 兜底文案
                "citations": [],  # 无引用
                "generation_status": STATUS_FALLBACK,  # 标记兜底
                "decision": "fallback",  # 判定改为兜底
                "gate_reason": "no_evidence",  # 原因
            }
        return {  # 正常回答
            "answer": check["final_answer"],  # 校验并清理无效标签后的答案
            "citations": check["citations"],  # 有效引用列表（dict）
            "generation_status": STATUS_ANSWERED,  # 正常回答
            "decision": "answer",  # 保持 answer
        }


def _safe_docs_index() -> dict[str, Any]:  # 读取 manifest 现行文档索引（异常时返回空，避免兜底再失败）
    try:  # 读取 manifest
        return docs_index()  # doc_id → DocMeta
    except Exception:  # manifest 异常
        return {}  # 返回空索引（方向参考会少 contact 项，但仍可用）


__all__ = ["NodeAnswerOutput", "build_refs", "build_prompt"]  # 对外导出
