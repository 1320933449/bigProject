"""无文字层扫描件拒绝测试（test/ingest/test_scanned_pdf.py，E15 / SPEC §9.1）。"""
from pathlib import Path  # 路径处理

import pytest  # 测试框架

from config.app_config import app_config  # 全局配置（用于重定向缓存目录）
from processor.common.error_codes import KBError, SCANNED_PDF_UNSUPPORTED  # 业务异常与错误码
from processor.common.schemas import DocMeta  # 文档登记结构
from processor.import_processor.parsers.pymupdf_parser import parse_document  # 本地解析入口
from processor.import_processor.pipeline import ingest_document  # 入库单文档入口

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "scanned_cn.pdf"  # 仓库内扫描件夹具路径


def _meta(path: Path) -> DocMeta:  # 构造测试用文档登记（指向夹具 PDF）
    return DocMeta(  # 逐字段构造
        doc_id="TST-SCAN", title="扫描件夹具", version="1.0", status="现行",  # 基本信息
        effective_date="2025-01-01", supersedes=None, equipment_model=[],  # 版本与型号
        department="设备部", contact="设备部-张工（合成）", category="sop",  # 部门与类别
        allowed_roles=["ALL"], allowed_departments=[], file_path=str(path), source="test",  # 权限与文件路径
    )


def test_scanned_pdf_fixture_exists():  # 夹具文件应随仓库提供
    assert FIXTURE.exists(), f"缺少扫描件夹具：{FIXTURE}"  # 缺失则直接失败


def test_scanned_pdf_rejected_without_text_layer(tmp_path, monkeypatch):  # 纯图片 PDF 应被拒绝（SCANNED_PDF_UNSUPPORTED）
    monkeypatch.setattr(app_config, "parsed_dir", str(tmp_path / "parsed"))  # 隔离解析缓存目录
    meta = _meta(FIXTURE)  # 文档登记
    with pytest.raises(KBError) as exc:  # 期望解析抛业务异常
        parse_document(meta)  # 解析扫描件夹具
    assert exc.value.code == SCANNED_PDF_UNSUPPORTED  # 错误码必须是 SCANNED_PDF_UNSUPPORTED
    assert "OCR" in exc.value.message  # 提示语须说明暂不支持 OCR
    assert not (tmp_path / "parsed" / meta.doc_id).exists()  # 失败时不得写出解析缓存产物


def test_scanned_pdf_ingest_no_chunks(tmp_path, monkeypatch):  # 入库流水线遇到扫描件应失败且不产生 chunk
    monkeypatch.setattr(app_config, "parsed_dir", str(tmp_path / "parsed"))  # 隔离解析缓存目录
    entry = ingest_document(_meta(FIXTURE), dry_run=True)  # 干跑入库（无需网络与索引）
    assert entry["status"] == "failed"  # 该文档应记录为失败
    assert entry["error_code"] == SCANNED_PDF_UNSUPPORTED  # 失败错误码正确
    assert "chunks" not in entry  # 失败在解析阶段，不应产生切片统计
