"""页码映射工具（parsers/page_map.py）。

约定：block 的 page（1 起）与 page_idx（0 起）满足 page == page_idx + 1。
"""
from __future__ import annotations  # 延迟类型解析

from processor.common.schemas import ParsedBlock  # 块结构


def page_of(page_idx: int) -> int:  # 页索引（0 起）→ 页码（1 起）
    return int(page_idx) + 1  # 页码 = 页索引 + 1（SPEC 不变量）


def blocks_to_content_list(blocks: list[ParsedBlock]) -> list[dict]:  # 把 block 列表转成落盘的 content_list.json 结构
    return [  # 每条记录字段固定
        {"block_id": b.block_id, "page_idx": b.page_idx, "page": b.page, "type": b.type, "text": b.text}  # 字段与 SPEC 对齐
        for b in blocks  # 遍历全部 block
    ]


def content_list_to_blocks(rows: list[dict]) -> list[ParsedBlock]:  # 从 content_list.json 恢复 block 列表（缓存读取）
    blocks: list[ParsedBlock] = []  # 结果列表
    for i, row in enumerate(rows or []):  # 逐行恢复
        page_idx = int(row.get("page_idx", i))  # 页索引
        blocks.append(ParsedBlock(  # 构造块对象
            block_id=int(row.get("block_id", i)),  # 块序号
            page=int(row.get("page", page_of(page_idx))),  # 页码
            page_idx=page_idx,  # 页索引
            type=str(row.get("type", "text")),  # 块类型
            text=str(row.get("text", "")),  # 文本
        ))
    return blocks  # 返回块列表


__all__ = ["page_of", "blocks_to_content_list", "content_list_to_blocks"]  # 对外导出
