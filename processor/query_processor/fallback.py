"""兜底输出构造（fallback.py，F6 / SPEC §5.5）。

红线：检索无结果不得让 LLM 自由发挥——本模块不调用 LLM，只从三类真实来源生成“方向参考”：
  ① 权限内候选文档 / 章节（来自 rrf_pool，已做权限过滤）；
  ② 责任部门 / 联系人（来自候选文档在 manifest 中的 department / contact）；
  ③ 建议关键词（候选章节标题词 / 问题关键词）。
"""
from __future__ import annotations  # 延迟类型解析

import re  # 提取问题关键词

from processor.common.schemas import Direction, DocMeta, FallbackOutcome, QueryUnderstanding, RetrievalHit  # 数据结构

NOTICE = "未在现行文件中找到确切依据。"  # 主声明（固定话术）
NOTICE_HISTORY_FORBIDDEN = "当前账号无权查看历史版本。"  # E21：无历史查看权限时的兜底声明
MODEL_NOTICE_TEMPLATE = "知识库暂无该型号现行文档：{models}。"  # E5 专用话术
DISCLAIMER = "以上仅为方向参考，非结论。"  # 结尾声明


def _question_keywords(question: str, limit: int = 3) -> list[str]:  # 从问题中提取候选关键词（按标点/空白切分）
    tokens = [t for t in re.split(r"[\s，。？?！!、；;：:,.()（）]+", question or "") if len(t) >= 2]  # 去掉过短 token
    out: list[str] = []  # 去重结果
    for t in tokens:  # 保序去重
        if t not in out:  # 未出现过
            out.append(t)  # 收集
        if len(out) >= limit:  # 达到上限
            break  # 结束
    return out  # 返回关键词


def build_fallback(  # 构造兜底输出
    reason: str,  # no_evidence / model_no_docs
    qu: QueryUnderstanding | None,  # 查询理解结果（E5 话术要用到型号）
    rrf_pool: list[RetrievalHit] | None,  # 权限过滤后的候选池（方向来源限定在此范围内）
    docs_meta: dict[str, DocMeta] | None,  # manifest 现行文档索引（doc_id → DocMeta）
    question: str = "",  # 用户原问题（关键词兜底用）
) -> FallbackOutcome:  # 返回兜底结果对象
    if reason == "history_forbidden":  # E21：无历史版本查看权限 → 明确提示，不暴露旧版存在
        text = "\n".join([NOTICE_HISTORY_FORBIDDEN, "", "【方向参考（仅供参考，非结论）】", "- 如确需查阅旧版，请联系文档归属部门负责人或系统管理员。", "", DISCLAIMER])  # 兜底文本
        return FallbackOutcome(notice=NOTICE_HISTORY_FORBIDDEN, model_notice=None, directions=[Direction(kind="contact", text="文档归属部门负责人 / 系统管理员")], stream_text=text)  # 返回
    pool = list(rrf_pool or [])  # 候选池（可空）
    meta_map = docs_meta or {}  # manifest 索引（可空）
    directions: list[Direction] = []  # 方向参考列表
    seen_texts: set[str] = set()  # 方向去重

    # ===== ① 相关文档 / 章节（只取候选池里出现过的，最多 3 条不同章节）=====
    seen_doc_sec: set[tuple[str, str]] = set()  # 已收集的 (doc_id, section_title)
    for hit in pool:  # 遍历候选
        key = (hit.doc_id, hit.section_title or "")  # 去重键
        if key in seen_doc_sec:  # 已收集
            continue  # 跳过
        seen_doc_sec.add(key)  # 标记
        text = f"《{hit.file_title}》{('· ' + hit.section_title) if hit.section_title else ''}"  # 展示文本
        if text not in seen_texts:  # 文本去重
            seen_texts.add(text)  # 标记
            directions.append(Direction(kind="doc_section", text=text, doc_id=hit.doc_id))  # 添加方向
        if len(seen_doc_sec) >= 3:  # 最多 3 条
            break  # 结束

    # ===== ② 责任部门 / 联系人（只取候选文档且在 manifest 中可访问的条目）=====
    seen_contacts: set[str] = set()  # 已收集的联系方式
    for hit in pool:  # 遍历候选
        meta = meta_map.get(hit.doc_id)  # 查 manifest（候选已按权限过滤，天然为可访问文档）
        if meta is None:  # manifest 中无该文档
            continue  # 跳过
        pieces = [x for x in (meta.department, meta.contact) if x]  # 部门 + 联系人
        if not pieces:  # 都没有
            continue  # 跳过
        text = " · ".join(pieces)  # 拼展示文本
        if text not in seen_contacts:  # 去重
            seen_contacts.add(text)  # 标记
            directions.append(Direction(kind="contact", text=text, doc_id=hit.doc_id))  # 添加方向
        if len(seen_contacts) >= 2:  # 最多 2 条
            break  # 结束

    # ===== ③ 建议关键词（候选章节标题词优先，其次问题关键词）=====
    kw: list[str] = []  # 关键词列表
    for hit in pool:  # 候选章节标题
        sec = (hit.section_title or "").strip()  # 章节标题
        if sec and sec not in kw:  # 去重
            kw.append(sec)  # 收集
        if len(kw) >= 3:  # 最多 3 个
            break  # 结束
    pool_doc_ids = {h.doc_id for h in pool}  # 候选池中出现的（当前用户可访问的）文档 ID
    hidden_titles = [m.title for did, m in meta_map.items() if did not in pool_doc_ids and getattr(m, "title", "")]  # 不可访问文档的标题（禁止在兜底文本中出现）
    for token in _question_keywords(question):  # 补充问题关键词
        if any(t in token or token in t for t in hidden_titles):  # 问题词包含不可访问文档标题时跳过（防止回声泄露受限标题）
            continue  # 跳过
        if token not in kw and len(kw) < 4:  # 去重且不超上限
            kw.append(token)  # 收集
    if kw:  # 有关键词时
        directions.append(Direction(kind="keyword", text="、".join(kw)))  # 添加方向

    # ===== 组装最终文本（结论声明 + 方向参考分区 + 免责声明）=====
    model_notice = None  # E5 专用提示（默认无）
    if reason == "model_no_docs":  # 识别到型号但库中无该型号文档
        models = "、".join((qu.equipment_models if qu else []) or []) or "（未知型号）"  # 型号展示
        model_notice = MODEL_NOTICE_TEMPLATE.format(models=models)  # 生成 E5 话术
    lines: list[str] = [NOTICE]  # 第一行：主声明
    if model_notice:  # 有 E5 提示时加在第二行
        lines.append(model_notice)  # 追加
    lines.append("")  # 空行
    lines.append("【方向参考（仅供参考，非结论）】")  # 方向区标题
    if directions:  # 有方向时逐条列出
        for d in directions:  # 按类型加前缀
            label = {"doc_section": "相关资料", "contact": "可咨询", "keyword": "建议关键词"}.get(d.kind, "参考")  # 中文前缀
            lines.append(f"- {label}：{d.text}")  # 列表行
    else:  # 没有任何方向（例如候选池为空）
        lines.append("- 暂无可提供的相关资料方向，建议联系系统管理员或查阅原始文档。")  # 中性提示（不编造）
    lines.append("")  # 空行
    lines.append(DISCLAIMER)  # 结尾声明
    stream_text = "\n".join(lines)  # 完整兜底文本
    return FallbackOutcome(notice=NOTICE, model_notice=model_notice, directions=directions, stream_text=stream_text)  # 返回结果


__all__ = ["NOTICE", "MODEL_NOTICE_TEMPLATE", "DISCLAIMER", "build_fallback"]  # 对外导出
