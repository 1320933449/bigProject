"""本地 PyMuPDF 解析 + 切块测试（临时生成中文文本型 PDF，不依赖网络）。"""
from pathlib import Path

import pytest

from config.app_config import app_config
from processor.common.error_codes import KBError, SCANNED_PDF_UNSUPPORTED
from processor.common.schemas import DocMeta
from processor.import_processor.chunkers.base import chunk_document
from processor.import_processor.parsers.pymupdf_parser import parse_document


def _make_meta(path: Path, doc_id="TST-001", version="1.0") -> DocMeta:
    return DocMeta(
        doc_id=doc_id, title="贴片机作业标准", version=version, status="现行",
        effective_date="2025-01-01", supersedes=None, equipment_model=["贴片机 SMT-800"],
        department="设备部", contact="设备部-张工（合成）", category="sop",
        allowed_roles=["ALL"], allowed_departments=[], file_path=str(path), source="test",
    )


def _write_text_pdf(path: Path, pages: list[list[str]]) -> None:
    import pymupdf
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        y = 60
        for line in lines:
            page.insert_text((50, y), line, fontname="china-s", fontsize=10)
            y += 18
    doc.save(str(path))
    doc.close()


def test_parse_and_structure_chunk(tmp_path, monkeypatch):
    monkeypatch.setattr(app_config, "parsed_dir", str(tmp_path / "parsed"))
    pdf = tmp_path / "SYN-001-v2.0.pdf"
    _write_text_pdf(pdf, [
        ["1 贴片机作业标准", "1.1 E01 报警处理", "第一步：按下急停按钮，确认设备停止运行。", "第二步：检查供料器是否卡料，清理卡料后复位。"],
        ["1.2 日常点检", "每日开班前检查气压是否在 0.5MPa 至 0.6MPa 之间。", "填写点检表并由班组长确认。", "第2页继续点检说明。"],
    ])
    meta = _make_meta(pdf)
    parsed = parse_document(meta)
    assert parsed.pages == 2 and parsed.parser == "pymupdf-text"
    assert all(b.page == b.page_idx + 1 for b in parsed.blocks)
    # 缓存命中
    parsed2 = parse_document(meta)
    assert len(parsed2.blocks) == len(parsed.blocks)
    # 结构感知切块
    chunks = chunk_document(parsed, meta, strategy="structure", max_chars=500, min_chars=300, overlap=80)
    assert len(chunks) >= 1
    assert all(1 <= len(c.content) <= 500 for c in chunks)
    assert all(c.acl_roles == ["ALL"] and c.doc_version == meta.version and c.status == "staging" for c in chunks)
    assert [c.index for c in chunks] == list(range(1, len(chunks) + 1))
    assert all(1 <= c.page <= c.page_end <= 2 for c in chunks)
    # 递归切块
    rchunks = chunk_document(parsed, meta, strategy="recursive", max_chars=80, min_chars=30, overlap=10)
    assert rchunks and all(len(c.content) <= 80 for c in rchunks)
    assert all(c.chunk_strategy == "recursive" for c in rchunks)


def test_scanned_pdf_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(app_config, "parsed_dir", str(tmp_path / "parsed"))
    pdf = tmp_path / "scan.pdf"
    _write_text_pdf(pdf, [["x"]])  # 仅 1 个字符，低于 PARSE_MIN_TEXT_CHARS=20 → 判定无文字层
    meta = _make_meta(pdf, doc_id="TST-002")
    with pytest.raises(KBError) as exc:
        parse_document(meta)
    assert exc.value.code == SCANNED_PDF_UNSUPPORTED


def test_missing_file_not_pdf(tmp_path):
    meta = _make_meta(tmp_path / "nope.pdf", doc_id="TST-003")
    with pytest.raises(KBError):
        parse_document(meta)
