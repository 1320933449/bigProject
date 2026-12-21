"""manifest 校验器测试（正例 = 仓库 manifests/docs.yaml；反例用临时文件）。"""
import pytest

from processor.common.error_codes import KBError, MANIFEST_INVALID
from processor.import_processor.validators.manifest_validator import (
    current_docs, docs_index, known_models, normalize_model, validate_manifest,
)


def test_repo_manifest_is_valid():
    metas = validate_manifest()
    doc_ids = {m.doc_id for m in metas}
    assert doc_ids == {f"SYN-00{i}" for i in range(1, 10)}
    assert len(metas) == 12  # 12 份文本型 PDF（含 3 组版本对的旧版条目）
    current = current_docs()
    assert len([m for m in current if m.status == "现行"]) == 9
    idx = docs_index()
    assert idx["SYN-001"].version == "2.0"  # 现行版本
    assert idx["SYN-003"].allowed_roles == ["HR", "MANAGER"]  # 受限文档
    assert normalize_model(" 贴片机  SMT-800 ") == "贴片机smt-800"
    assert "贴片机smt-800" in known_models()


def _write_manifest(tmp_path, body: str):
    p = tmp_path / "docs.yaml"
    p.write_text(body, encoding="utf-8")
    return str(p)


def test_manifest_rejects_missing_acl_and_multiple_active(tmp_path):
    bad = """
docs:
  - doc_id: D1
    title: t
    version: "1.0"
    status: 现行
    effective_date: "2025-01-01"
    supersedes: null
    equipment_model: []
    department: 设备部
    contact: 合成
    category: sop
    allowed_roles: []
    allowed_departments: []
    file_path: data/raw/x.pdf
  - doc_id: D1
    title: t
    version: "2.0"
    status: 现行
    effective_date: "2025-02-01"
    supersedes: "1.0"
    equipment_model: []
    department: 设备部
    contact: 合成
    category: sop
    allowed_roles: [ALL]
    allowed_departments: []
    file_path: data/raw/y.pdf
"""
    path = _write_manifest(tmp_path, bad)
    with pytest.raises(KBError) as exc:
        validate_manifest(path)
    assert exc.value.code == MANIFEST_INVALID
    errors = "；".join(exc.value.detail["errors"])
    assert "allowed_roles 不能为空" in errors
    assert "多个现行版本" in errors


def test_manifest_rejects_bad_date_and_unknown_role(tmp_path):
    bad = """
docs:
  - doc_id: D2
    title: t
    version: "1.0"
    status: 现行
    effective_date: "2025/01/01"
    supersedes: null
    equipment_model: []
    department: 设备部
    contact: 合成
    category: sop
    allowed_roles: [NO_SUCH_ROLE]
    allowed_departments: []
    file_path: data/raw/x.pdf
"""
    path = _write_manifest(tmp_path, bad)
    with pytest.raises(KBError) as exc:
        validate_manifest(path)
    errors = "；".join(exc.value.detail["errors"])
    assert "YYYY-MM-DD" in errors
    assert "NO_SUCH_ROLE" in errors
