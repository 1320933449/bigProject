"""递归切片策略（recursive_chunker.py，兜底策略，F2 / SPEC §5.2）。

规则：全文按分隔符顺序（段落 → 换行 → 句号/问号/分号/点）递归切分至 ≤ max_chars，相邻重叠 ≤ overlap；
通过字符偏移反查每个片段覆盖的页码区间（page / page_end）；section_title 为空时回退文档标题。
"""
from __future__ import annotations  # 延迟类型解析

import bisect  # 二分查找偏移对应的页
from typing import Any  # 类型注解

from processor.common.constants import STRATEGY_RECURSIVE  # 策略标识
from processor.common.schemas import Chunk, DocMeta, ParsedDocument  # 数据结构
from processor.import_processor.chunkers.base import build_chunk, recursive_split  # 公共构造与递归切分


def _full_text_with_pages(parsed: ParsedDocument) -> tuple[str, list[int], list[int]]:  # 拼接全文并记录每页结束偏移
    text_parts: list[str] = []  # 文本片段
    page_ends: list[int] = []  # 每个页段结束偏移（升序）
    page_nos: list[int] = []  # 对应的页码
    offset = 0  # 当前累计长度
    for b in parsed.blocks:  # 按块顺序拼接
        piece = b.text + "\n\n"  # 每块后加段间空行
        text_parts.append(piece)  # 收集
        offset += len(piece)  # 累计偏移
        if page_ends and page_nos[-1] == b.page:  # 同页：更新该页结束偏移
            page_ends[-1] = offset  # 扩展本页范围
        else:  # 新的一页
            page_ends.append(offset)  # 记录结束偏移
            page_nos.append(b.page)  # 记录页码
    return "".join(text_parts), page_ends, page_nos  # 返回全文与页映射


def _page_at(pos: int, page_ends: list[int], page_nos: list[int]) -> int:  # 给定字符偏移返回所在页码（1 起）
    idx = bisect.bisect_right(page_ends, max(0, pos))  # 找到第一个结束偏移 > pos 的页
    idx = min(idx, len(page_nos) - 1)  # 越界保护
    return page_nos[idx] if page_nos else 1  # 返回页码


def chunk_recursive(parsed: ParsedDocument, meta: DocMeta, *, max_chars: int, overlap: int) -> list[Chunk]:  # 递归切块入口
    full_text, page_ends, page_nos = _full_text_with_pages(parsed)  # 拼全文 + 页映射
    pieces = recursive_split(full_text, max_chars, overlap)  # 递归切分（≤ max_chars，重叠 ≤ overlap）
    chunks: list[Chunk] = []  # 结果列表
    cursor = 0  # 已匹配到的字符位置（用于顺序定位重叠片段）
    for index, piece in enumerate(pieces, start=1):  # 逐片段编号（从 1 开始）
        pos = full_text.find(piece, cursor)  # 从 cursor 起定位该片段（重叠片段也能顺序找到）
        if pos < 0:  # 兜底：从头再找一次
            pos = max(0, full_text.find(piece))  # 取首次出现位置
        cursor = pos + 1  # 下一次从当前位置之后继续查找
        page = _page_at(pos, page_ends, page_nos)  # 片段起始页
        page_end = _page_at(pos + max(0, len(piece) - 1), page_ends, page_nos)  # 片段结束页
        chunks.append(build_chunk(  # 构造完整 Chunk
            meta,  # 文档元数据
            index=index,  # 文档级序号
            content=piece,  # 正文
            page=page,  # 起始页
            page_end=page_end,  # 结束页
            section_title=meta.title,  # 递归策略不识别章节，回退文档标题
            parent_title=meta.title,  # 上级标题回退文档标题
            part=index,  # 章节内序号（整篇视为一节）
            strategy=STRATEGY_RECURSIVE,  # 策略标识
        ))
    return chunks  # 返回切块结果


__all__ = ["chunk_recursive"]  # 对外导出
