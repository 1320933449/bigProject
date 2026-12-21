"""本地 PyMuPDF 文本型 PDF 解析器（pymupdf_parser.py，F1 / D12）。

- 仅支持有文字层的文本型 PDF；无 OCR、不调用外部接口、不需要 COS；
- 逐页抽取文本块 → 写 full.md / content_list.json / meta.json 到 data/parsed/<doc_id>/<version>/；
- 扫描件/无文字层（全文字符数 < PARSE_MIN_TEXT_CHARS，含纯图片零文本块）→ 抛 SCANNED_PDF_UNSUPPORTED（提示暂不支持 OCR）；
- 加密 → PARSE_ENCRYPTED；损坏 → PARSE_CORRUPT；空 PDF（无页面）→ PARSE_EMPTY；非 PDF/不存在 → NOT_PDF；
- 失败重试 parse_max_retry 次，超时 parse_timeout 秒 → PDF_PARSE_FAILED。
"""
from __future__ import annotations  # 延迟类型解析

import hashlib  # 计算源文件 SHA-256（缓存键）
import json  # 落盘 JSON
import re  # 标题启发式识别
import time  # 计时与超时判断
from datetime import datetime, timezone  # 解析时间
from pathlib import Path  # 路径处理
from typing import Optional  # 类型注解

from config.app_config import app_config  # 全局配置
from processor.common.error_codes import (  # 错误码
    NOT_PDF, PAGE_MAP_MISSING, PARSE_CORRUPT, PARSE_EMPTY, PARSE_ENCRYPTED,
    PDF_PARSE_FAILED, SCANNED_PDF_UNSUPPORTED,
)
from processor.common.schemas import DocMeta, ParsedBlock, ParsedDocument  # 数据结构
from processor.import_processor.parsers.base import ParseError  # 解析异常
from processor.import_processor.parsers.page_map import blocks_to_content_list, content_list_to_blocks, page_of  # 页码映射

_TITLE_RE = re.compile(  # 标题启发式：中文条款/编号式标题或 Markdown 标题
    r"^(第[一二三四五六七八九十百零\d]+[章节条款部分篇]|[一二三四五六七八九十]+、|\d+(\.\d+)*[\s、.．]|#{1,6}\s)"
)


def _open_fitz():  # 延迟导入 PyMuPDF（兼容 pymupdf / fitz 两种导入名）
    try:  # 新版包名
        import pymupdf  # type: ignore  # PyMuPDF 2.x
        return pymupdf  # 返回模块
    except Exception:  # 回退旧名
        import fitz  # type: ignore  # 旧别名
        return fitz  # 返回模块


def _sha256_file(path: Path) -> str:  # 计算文件 SHA-256 十六进制串
    digest = hashlib.sha256()  # 初始化哈希器
    with path.open("rb") as fh:  # 二进制打开
        for block in iter(lambda: fh.read(1024 * 1024), b""):  # 分块读取
            digest.update(block)  # 累加哈希
    return digest.hexdigest()  # 返回十六进制


def _is_title(text: str) -> bool:  # 判断一段文本是否像章节标题
    t = (text or "").strip()  # 去首尾空白
    if "\n" in t or len(t) < 2 or len(t) > 40:  # 多行/过长/过短都不是标题
        return False  # 不是标题
    if t.endswith(("。", "；", ";", ".", "，", ",")):  # 以句末标点结尾的一般是正文
        return False  # 不是标题
    return bool(_TITLE_RE.match(t))  # 命中编号式标题模式


def _extract_blocks(fitz_mod, pdf_path: Path) -> tuple[int, list[ParsedBlock]]:  # 逐页抽取文本块（按阅读顺序）
    try:  # 打开 PDF
        doc = fitz_mod.open(str(pdf_path))  # 打开文件
    except Exception as exc:  # 打开失败
        raise ParseError(PARSE_CORRUPT, f"PDF 无法打开：{exc}") from exc  # 视为损坏
    try:  # 确保关闭文档
        if getattr(doc, "needs_pass", False):  # 需要密码
            raise ParseError(PARSE_ENCRYPTED, "PDF 已加密，拒绝解析")  # 加密 PDF（E15）
        page_count = int(doc.page_count)  # 总页数
        if page_count <= 0:  # 没有任何页面
            raise ParseError(PARSE_EMPTY, "PDF 没有页面")  # 空 PDF（E15）
        blocks: list[ParsedBlock] = []  # 结果块列表
        block_id = 0  # 全局块序号
        for pno in range(page_count):  # 逐页处理
            page = doc.load_page(pno)  # 取第 pno 页（0 起）
            raw_blocks = page.get_text("blocks") or []  # 取文本块（元组：坐标、文本、块号、类型）
            raw_blocks = sorted(raw_blocks, key=lambda b: (round(float(b[1]), 1), float(b[0])))  # 按 y 再按 x 排序（阅读顺序）
            for b in raw_blocks:  # 遍历页面内的块
                text = (b[4] or "").strip() if len(b) > 4 else ""  # 第 5 个元素是文本内容
                if not text:  # 跳过空块（如图片块）
                    continue  # 继续
                blocks.append(ParsedBlock(  # 记录一个文本块
                    block_id=block_id,  # 块序号
                    page=page_of(pno),  # 页码（1 起）
                    page_idx=pno,  # 页索引（0 起）
                    type="title" if _is_title(text) else "text",  # 标题/正文
                    text=text,  # 块文本
                ))
                block_id += 1  # 序号递增
        return page_count, blocks  # 返回页数与块列表
    finally:  # 无论成功失败都关闭
        try:  # 关闭文档句柄
            doc.close()  # 释放文件
        except Exception:  # 忽略关闭异常
            pass  # 结束


def _build_markdown(pages: int, blocks: list[ParsedBlock]) -> str:  # 生成 full.md 文本（按页拼接）
    lines: list[str] = []  # 行缓存
    for pno in range(pages):  # 每页输出一个小节
        page_blocks = [b.text for b in blocks if b.page_idx == pno]  # 该页的全部块
        if not page_blocks:  # 空页跳过
            continue  # 继续下一页
        lines.append(f"## 第{pno + 1}页")  # 页标题（保留页码线索）
        lines.extend(page_blocks)  # 正文块
        lines.append("")  # 页间空行
    return "\n\n".join(lines)  # 拼接为 Markdown 文本


def _cache_dir(doc: DocMeta) -> Path:  # 计算某文档某版本的缓存目录
    return Path(app_config.parsed_dir) / doc.doc_id / doc.version  # data/parsed/<doc_id>/<version>/


def parse_document(doc: DocMeta, force: bool = False) -> ParsedDocument:  # 解析入口（带缓存 / 重试 / 超时）
    pdf_path = Path(doc.file_path)  # 源 PDF 路径
    if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":  # 文件不存在或不是 PDF
        raise ParseError(NOT_PDF, f"文件不存在或不是 PDF：{pdf_path}")  # E15
    cache_dir = _cache_dir(doc)  # 缓存目录
    meta_path = cache_dir / "meta.json"  # 缓存元数据文件
    source_sha = _sha256_file(pdf_path)  # 源文件哈希
    if not force and meta_path.exists() and (cache_dir / "content_list.json").exists():  # 命中缓存条件
        cached = json.loads(meta_path.read_text(encoding="utf-8"))  # 读取缓存元数据
        if (  # 源文件、解析器、版本都一致才复用缓存
            cached.get("source_sha256") == source_sha  # 源文件未变
            and cached.get("parser") == "pymupdf-text"  # 解析器一致
            and cached.get("parser_version") == app_config.parser_version  # 解析器版本一致
        ):
            blocks = content_list_to_blocks(json.loads((cache_dir / "content_list.json").read_text(encoding="utf-8")))  # 恢复块
            return ParsedDocument(  # 直接返回缓存结果
                doc_id=doc.doc_id, doc_version=doc.version, source_sha256=source_sha,  # 基本标识
                parser="pymupdf-text", parsed_at=str(cached.get("parsed_at", "")),  # 解析器与时间
                cache_dir=str(cache_dir), md_path=str(cache_dir / "full.md"), pages=int(cached.get("pages", 0)),  # 路径与页数
                blocks=blocks, stats=dict(cached.get("stats", {})),  # 块与统计
            )

    fitz_mod = _open_fitz()  # 加载 PyMuPDF
    last_error: Optional[Exception] = None  # 记录最后一次错误
    for attempt in range(app_config.parse_max_retry + 1):  # 首次 + 重试
        start = time.time()  # 开始计时
        try:  # 执行解析并做超时/空文本检查
            pages, blocks = _extract_blocks(fitz_mod, pdf_path)  # 抽取块
            if time.time() - start > app_config.parse_timeout:  # 超时判定
                raise ParseError(PDF_PARSE_FAILED, f"解析超时（>{app_config.parse_timeout}s）")  # E16
            text_chars = sum(len(re.sub(r"\s", "", b.text)) for b in blocks)  # 统计有效字符数（去空白；纯图片页为 0）
            if text_chars < app_config.parse_min_text_chars:  # 字符数过少（含 0 个文本块）→ 无文字层/扫描件
                raise ParseError(SCANNED_PDF_UNSUPPORTED, "该 PDF 无文字层（疑似扫描件），本期暂不支持 OCR（OCR 后期迭代再上）")  # E15
            # ===== 写缓存产物 =====
            cache_dir.mkdir(parents=True, exist_ok=True)  # 确保缓存目录存在
            md_path = cache_dir / "full.md"  # Markdown 路径
            md_path.write_text(_build_markdown(pages, blocks), encoding="utf-8")  # 落盘全文
            content_list = blocks_to_content_list(blocks)  # 规范化块列表
            (cache_dir / "content_list.json").write_text(json.dumps(content_list, ensure_ascii=False, indent=1), encoding="utf-8")  # 落盘块
            parsed_at = datetime.now(timezone.utc).isoformat()  # 解析时间
            stats = {  # 统计信息
                "pages": pages,  # 页数
                "block_count": len(blocks),  # 块数
                "text_blocks": sum(1 for b in blocks if b.type == "text"),  # 正文块数
                "title_blocks": sum(1 for b in blocks if b.type == "title"),  # 标题块数
                "chars": text_chars,  # 有效字符数
            }
            meta = {  # 缓存元数据
                "doc_id": doc.doc_id, "doc_version": doc.version,  # 标识
                "source_sha256": source_sha,  # 源文件哈希
                "parser": "pymupdf-text", "parser_version": app_config.parser_version,  # 解析器信息
                "parsed_at": parsed_at, "pages": pages, "stats": stats,  # 时间/页数/统计
            }
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")  # 落盘元数据
            return ParsedDocument(  # 返回解析结果
                doc_id=doc.doc_id, doc_version=doc.version, source_sha256=source_sha,  # 基本标识
                parser="pymupdf-text", parsed_at=parsed_at, cache_dir=str(cache_dir),  # 解析信息与目录
                md_path=str(md_path), pages=pages, blocks=blocks, stats=stats,  # 产物与统计
            )
        except ParseError as exc:  # 已分类的解析错误
            if exc.code in (SCANNED_PDF_UNSUPPORTED, PARSE_ENCRYPTED, PARSE_CORRUPT, PARSE_EMPTY, NOT_PDF):  # 不可重试类
                raise  # 直接抛出（E15）
            last_error = exc  # 可重试类（PDF_PARSE_FAILED）
        except Exception as exc:  # 未预期异常统一归为解析失败
            last_error = ParseError(PDF_PARSE_FAILED, f"本地 PyMuPDF 解析失败：{exc}", detail={"attempt": attempt})  # 包装
        time.sleep(0.05)  # 重试前短暂等待
    raise last_error if isinstance(last_error, ParseError) else ParseError(PDF_PARSE_FAILED, str(last_error))  # 重试耗尽后抛出（E16）


def parse_for_meta(meta: DocMeta, force: bool = False) -> ParsedDocument:  # 语义化别名（供流水线调用）
    return parse_document(meta, force=force)  # 转调


__all__ = ["parse_document", "parse_for_meta"]  # 对外导出
