"""结构感知切片策略（structure_chunker.py，默认策略，F2 / SPEC §5.2）。

规则：
1) 按 type=="title" 的块划分章节，**不跨章节合并**；
2) 单章节超过 max_chars：按页分段贪心装箱；单个块/页段超长时用递归规则切分（重叠 ≤ overlap）；
3) 同章节下相邻片段 < min_chars 时向后合并，合并后 ≤ max_chars；
4) section_title = 章节标题；parent_title 回退为同 section_title（父子块为 P1，不建）。
"""
from __future__ import annotations  # 延迟类型解析

from typing import Any  # 类型注解

from processor.common.schemas import Chunk, DocMeta, ParsedBlock, ParsedDocument  # 数据结构
from processor.import_processor.chunkers.base import build_chunk, recursive_split  # 公共构造与递归工具
from processor.common.constants import STRATEGY_STRUCTURE  # 策略标识


def _split_sections(blocks: list[ParsedBlock]) -> list[tuple[str, list[ParsedBlock]]]:  # 把块序列按标题切成分节
    sections: list[tuple[str, list[ParsedBlock]]] = []  # (章节标题, 正文块列表)
    current_title = ""  # 当前章节标题
    current_blocks: list[ParsedBlock] = []  # 当前章节正文块
    for b in blocks:  # 顺序遍历块
        if b.type == "title":  # 遇到标题块：开启新章节
            if current_title or current_blocks:  # 先收尾上一节（无标题前言也算一节）
                sections.append((current_title, current_blocks))  # 保存上一节
            current_title = b.text.strip()  # 新标题
            current_blocks = []  # 清空正文
        else:  # 正文块归入当前章节
            current_blocks.append(b)  # 追加
    if current_title or current_blocks:  # 收尾最后一节
        sections.append((current_title, current_blocks))  # 保存
    return sections  # 返回全部章节


def _page_segments(blocks: list[ParsedBlock]) -> list[tuple[int, str]]:  # 把章节内块按“连续同页”合并成 (页码, 文本) 段
    segs: list[tuple[int, str]] = []  # 结果列表
    for b in blocks:  # 逐个块
        if segs and segs[-1][0] == b.page:  # 与上一段同页
            segs[-1] = (b.page, segs[-1][1] + "\n" + b.text)  # 合并文本
        else:  # 新的一页
            segs.append((b.page, b.text))  # 新段
    return segs  # 返回页段


def _split_section(title: str, blocks: list[ParsedBlock], max_chars: int, min_chars: int, overlap: int) -> list[dict[str, Any]]:  # 切一个章节，返回中间片段列表
    pieces: list[dict[str, Any]] = []  # 片段列表（content/page/page_end）
    cur_parts: list[str] = []  # 当前装箱中的文本片段
    cur_len = 0  # 当前内容长度
    cur_page = 0  # 当前起始页
    cur_page_end = 0  # 当前结束页

    def flush() -> None:  # 把当前装箱结果落成一个片段
        nonlocal cur_parts, cur_len, cur_page, cur_page_end  # 修改闭包变量
        if cur_parts:  # 有内容才落盘
            pieces.append({"content": "\n".join(cur_parts).strip(), "page": cur_page, "page_end": cur_page_end})  # 记录片段
        cur_parts, cur_len, cur_page, cur_page_end = [], 0, 0, 0  # 重置装箱状态

    for page, text in _page_segments(blocks):  # 逐页段装箱
        text = text.strip()  # 去空白
        if not text:  # 空段跳过
            continue  # 继续
        if len(text) > max_chars:  # 单页段超长：先落盘已装箱内容，再递归切分该段
            flush()  # 落盘当前装箱
            for sub in recursive_split(text, max_chars, overlap):  # 递归切分（≤ max_chars，重叠 ≤ overlap）
                pieces.append({"content": sub, "page": page, "page_end": page})  # 每个子片独立成段（页码相同）
            continue  # 处理下一段
        if cur_parts and cur_len + 1 + len(text) > max_chars:  # 再装会超上限：先落盘
            flush()  # 落盘当前装箱
        if not cur_parts:  # 新装箱起点
            cur_page = page  # 记录起始页
        cur_parts.append(text)  # 装入文本
        cur_len = cur_len + (1 if cur_len else 0) + len(text)  # 累计长度（含换行分隔）
        cur_page_end = page  # 更新结束页
    flush()  # 收尾落盘

    # ===== 短块向后合并（同章节内，合并后不超过 max_chars）=====
    merged: list[dict[str, Any]] = []  # 合并后的结果
    for piece in pieces:  # 逐片段
        if (  # 需要合并的条件：当前累计片段过短 + 同章节（天然满足）+ 合并后不超上限
            merged  # 已有可合并目标
            and len(merged[-1]["content"]) < min_chars  # 上一片段偏短
            and len(merged[-1]["content"]) + 1 + len(piece["content"]) <= max_chars  # 合并后不超上限
        ):
            merged[-1]["content"] = merged[-1]["content"] + "\n" + piece["content"]  # 合并正文
            merged[-1]["page_end"] = piece["page_end"]  # 扩展结束页
        else:  # 不合并
            merged.append(dict(piece))  # 复制为独立片段
    return merged  # 返回该章节的片段列表


def chunk_structure(parsed: ParsedDocument, meta: DocMeta, *, max_chars: int, min_chars: int, overlap: int) -> list[Chunk]:  # 结构感知切块入口
    chunks: list[Chunk] = []  # 最终结果
    index = 0  # 文档级片段序号（从 1 开始）
    for section_title, blocks in _split_sections(parsed.blocks):  # 逐章节处理
        if not blocks:  # 标题下没有正文（如连续两个标题）
            continue  # 跳过（不产生空 chunk）
        pieces = _split_section(section_title, blocks, max_chars, min_chars, overlap)  # 切出片段
        for part, piece in enumerate(pieces, start=1):  # 章节内序号从 1 开始
            index += 1  # 文档级序号递增
            chunks.append(build_chunk(  # 构造完整 Chunk
                meta,  # 文档元数据
                index=index,  # 文档级序号
                content=piece["content"],  # 正文
                page=piece["page"],  # 起始页
                page_end=piece["page_end"],  # 结束页
                section_title=section_title or meta.title,  # 章节标题
                parent_title=section_title or meta.title,  # 上级标题（本期无父子块，回退为章节标题）
                part=part,  # 章节内序号
                strategy=STRATEGY_STRUCTURE,  # 策略标识
            ))
    return chunks  # 返回切块结果


__all__ = ["chunk_structure"]  # 对外导出
