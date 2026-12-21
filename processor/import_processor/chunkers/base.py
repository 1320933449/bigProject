"""切块模块公共部分（chunkers/base.py，F2）。

职责：提供 Chunk 构造 helper 与统一入口 chunk_document（按策略分发并做不变量校验）。
不变量：1 ≤ len(content) ≤ max_chars；元数据 100% 非空；acl_roles 非空；index 从 1 连续递增。
"""
from __future__ import annotations  # 延迟类型解析

from typing import Optional  # 类型注解

from config.app_config import app_config  # 默认参数
from processor.common.constants import CHUNK_STATUS_STAGING, STRATEGY_RECURSIVE, STRATEGY_STRUCTURE  # 常量
from processor.common.error_codes import KBError, MANIFEST_INVALID  # 统一错误（空结果/元数据缺失）
from processor.common.schemas import Chunk, DocMeta, ParsedDocument  # 数据结构


def build_chunk(  # 用文档元数据 + 片段信息构造一个完整 Chunk
    meta: DocMeta,  # 文档登记信息（提供版本、ACL、型号等）
    *,
    index: int,  # 文档内片段序号（从 1 开始）
    content: str,  # 片段正文
    page: int,  # 起始页（1 起）
    page_end: int,  # 结束页（1 起）
    section_title: str,  # 所属章节标题
    parent_title: str,  # 上级标题（无则与 section_title 相同）
    part: int,  # 同章节内序号（1 起）
    strategy: str,  # 切片策略（structure / recursive）
) -> Chunk:  # 返回构造好的 Chunk
    return Chunk(  # 逐字段构造（元数据全部来自 manifest，保证 100% 非空）
        chunk_key=f"{meta.doc_id}:{meta.version}:{index}",  # 业务键
        index=index,  # 片段序号
        doc_id=meta.doc_id,  # 文档 ID
        file_title=meta.title,  # 文档标题（引用展示名）
        doc_version=meta.version,  # 版本号
        status=CHUNK_STATUS_STAGING,  # 新切出的片段一律为 staging（激活前不可检索）
        effective_date=meta.effective_date,  # 生效日期
        content=content.strip(),  # 正文（去首尾空白）
        page=int(page),  # 起始页
        page_end=int(max(page, page_end)),  # 结束页（不小于起始页）
        section_title=section_title or meta.title,  # 章节标题（空则回退文档标题）
        parent_title=parent_title or section_title or meta.title,  # 上级标题（空则回退章节/文档标题）
        part=int(part),  # 章节内序号
        equipment_model=list(meta.equipment_model),  # 型号数组（可空）
        department=meta.department,  # 责任部门
        acl_roles=list(meta.allowed_roles),  # 角色 ACL（非空）
        acl_departments=list(meta.allowed_departments),  # 部门 ACL（可空）
        chunk_strategy=strategy,  # 策略标识
        source_path=meta.file_path,  # 原 PDF 路径
    )


def _validate_chunks(chunks: list[Chunk], max_chars: int) -> None:  # 校验切块结果是否满足不变量
    if not chunks:  # 没有任何片段
        raise KBError(MANIFEST_INVALID, "切块结果为空：没有可用的文本块")  # 明确报错
    for i, c in enumerate(chunks, start=1):  # 逐个检查
        if c.index != i:  # index 必须从 1 连续递增
            raise KBError(MANIFEST_INVALID, f"chunk index 不连续：期望 {i}，实际 {c.index}")  # 报错
        if not c.content or len(c.content) > max_chars:  # 空内容或超长
            raise KBError(MANIFEST_INVALID, f"chunk {c.chunk_key} 长度非法：{len(c.content)}（上限 {max_chars}）")  # 报错
        if not c.acl_roles:  # 角色 ACL 不能为空
            raise KBError(MANIFEST_INVALID, f"chunk {c.chunk_key} 缺少 acl_roles")  # 报错
        if c.page < 1 or c.page_end < c.page:  # 页码合法性
            raise KBError(MANIFEST_INVALID, f"chunk {c.chunk_key} 页码非法：{c.page}-{c.page_end}")  # 报错


def chunk_document(  # 统一切块入口：按策略分发 + 校验
    parsed: ParsedDocument,  # 解析结果（blocks 带页码）
    meta: DocMeta,  # 文档登记信息
    *,
    strategy: Optional[str] = None,  # 策略（默认取 app_config.chunk_strategy）
    max_chars: Optional[int] = None,  # 切块上限（默认 app_config.chunk_max_chars）
    min_chars: Optional[int] = None,  # 合并下限（默认 app_config.chunk_min_chars）
    overlap: Optional[int] = None,  # 递归重叠（默认 app_config.chunk_overlap）
) -> list[Chunk]:  # 返回 Chunk 列表
    strat = (strategy or app_config.chunk_strategy).strip().lower()  # 解析策略名
    mx = int(max_chars or app_config.chunk_max_chars)  # 上限
    mn = int(min_chars or app_config.chunk_min_chars)  # 下限
    ov = int(overlap if overlap is not None else app_config.chunk_overlap)  # 重叠
    if not parsed.blocks:  # 没有块可切
        raise KBError(MANIFEST_INVALID, "切块失败：解析结果没有任何文本块")  # 明确报错
    if strat == STRATEGY_STRUCTURE:  # 结构感知策略
        from processor.import_processor.chunkers import structure_chunker  # 延迟导入避免循环依赖
        chunks = structure_chunker.chunk_structure(parsed, meta, max_chars=mx, min_chars=mn, overlap=ov)  # 执行切块
    elif strat == STRATEGY_RECURSIVE:  # 递归策略
        from processor.import_processor.chunkers import recursive_chunker  # 延迟导入避免循环依赖
        chunks = recursive_chunker.chunk_recursive(parsed, meta, max_chars=mx, overlap=ov)  # 执行切块
    else:  # 未知策略
        raise KBError(MANIFEST_INVALID, f"未知切片策略：{strat}")  # 报错
    _validate_chunks(chunks, mx)  # 统一不变量校验
    return chunks  # 返回结果


def recursive_split(text: str, max_chars: int, overlap: int) -> list[str]:  # 按 SPEC 分隔符递归切分（超长章节/长块用）
    from langchain_text_splitters import RecursiveCharacterTextSplitter  # 沿用骨架的递归切分器
    splitter = RecursiveCharacterTextSplitter(  # 构造切分器
        separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " "],  # SPEC 规定的分隔符顺序
        chunk_size=max(1, int(max_chars)),  # 块大小上限
        chunk_overlap=max(0, min(int(overlap), max(0, int(max_chars) - 1))),  # 重叠（不得 >= chunk_size）
        length_function=len,  # 按字符数计
        keep_separator=True,  # 保留分隔符，避免语义断裂
    )
    pieces = [p.strip() for p in splitter.split_text(text) if p and p.strip()]  # 切分并去空
    out: list[str] = []  # 输出列表（对无分隔符超长串再做硬切）
    for p in pieces:  # 逐片检查长度
        while len(p) > max_chars:  # 超过上限的“硬串”
            out.append(p[:max_chars])  # 按上限硬切一段
            p = p[max_chars - overlap:] if max_chars > overlap else p[max_chars:]  # 保留重叠（极端参数时直接切掉）
        if p.strip():  # 剩余非空
            out.append(p.strip())  # 收集
    return out  # 返回切分结果


__all__ = ["build_chunk", "chunk_document", "recursive_split"]  # 对外导出
