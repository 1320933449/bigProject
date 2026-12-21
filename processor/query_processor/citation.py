"""引用解析与校验（citation.py，F5 / E11 / SPEC §5.5）。

格式：`[<file_title> <doc_version> · 第<X>页]` 或 `[<file_title> <doc_version> · 第<X>–<Y>页]`
校验：逐个标签比对传入的 RefDoc：file_title、doc_version 完全相等且页范围落在 [page, page_end] → 有效；
      无效标签从文本中移除（记 removed_invalid）；citations 按首次出现顺序去重，quote 取原文前 200 字。
"""
from __future__ import annotations  # 延迟类型解析

import re  # 解析引用标签
from dataclasses import asdict  # Citation 转字典
from typing import Any  # 类型注解

from processor.common.schemas import Citation, RefDoc  # 数据结构

# 引用标签正则：标题（不含方括号与换行）+ 空白 + 版本（不含空白/·）+ · + 第X页 / 第X–Y页
TAG_RE = re.compile(
    r"\[(?P<title>[^\[\]\n]+?)\s+(?P<ver>[^\s\[\]·]+)\s*·\s*第\s*(?P<p1>\d+)\s*(?:[–\-~—]\s*(?P<p2>\d+)\s*)?页\]"
)


def _page_text(r: RefDoc) -> str:  # 资料页码范围展示（用于 Prompt）
    return f"第{r.page}页" if r.page == r.page_end else f"第{r.page}–{r.page_end}页"  # 单页/跨页


def verify_citations(answer: str, refs: list[RefDoc]) -> dict[str, Any]:  # 校验回答中的引用，返回 {final_answer, citations, removed_invalid}
    text = answer or ""  # 原始回答文本
    removed = 0  # 被移除的无效引用数
    found: list[Citation] = []  # 有效引用（按首次出现顺序去重）
    seen: set[tuple] = set()  # 去重集合
    invalid_spans: list[tuple[int, int]] = []  # 无效标签的位置（之后统一删除）

    for m in TAG_RE.finditer(text):  # 逐个匹配引用标签
        title, ver = m.group("title").strip(), m.group("ver").strip()  # 标题与版本
        p1 = int(m.group("p1"))  # 起始页
        p2 = int(m.group("p2")) if m.group("p2") else p1  # 结束页（无则等于起始页）
        matched: RefDoc | None = None  # 命中的参考资料
        for r in refs:  # 在传入的 refs 中查找
            if r.file_title == title and r.doc_version == ver and r.page <= p1 <= r.page_end and r.page <= p2 <= r.page_end and p1 <= p2:  # 全部一致才有效
                matched = r  # 记录命中
                break  # 找到一个即可
        if matched is None:  # 无效引用
            removed += 1  # 计数
            invalid_spans.append(m.span())  # 记录删除区间
            continue  # 不生成 citation
        key = (matched.ref_no, p1, p2)  # 去重键
        if key in seen:  # 已记录过
            continue  # 跳过
        seen.add(key)  # 标记
        found.append(Citation(  # 生成有效引用对象
            ref_no=matched.ref_no,  # 资料编号
            doc_id=matched.doc_id,  # 文档 ID
            file_title=matched.file_title,  # 文档标题
            doc_version=matched.doc_version,  # 版本
            page=p1,  # 起始页（引用标注页）
            page_end=p2,  # 结束页
            quote=(matched.content or "").strip()[:200],  # 原句摘录（最多 200 字）
        ))

    final_text = text  # 清理后的文本
    for start, end in reversed(invalid_spans):  # 从后往前删除无效标签（避免偏移错乱）
        final_text = final_text[:start] + final_text[end:]  # 删除区间
    return {  # 返回校验结果
        "final_answer": final_text.strip(),  # 清理后的回答
        "citations": [asdict(c) for c in found],  # 转成 dict 列表（JSON 友好）
        "removed_invalid": removed,  # 被移除数量
    }


__all__ = ["TAG_RE", "verify_citations", "_page_text"]  # 对外导出
