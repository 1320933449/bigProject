"""契约与鉴权单元测试（不依赖网络/外部服务）。"""
import pytest

from processor.common.error_codes import (
    KBError, MANIFEST_INVALID, ERROR_TO_E_CASE, SCANNED_PDF_UNSUPPORTED, AUTH_INVALID,
)
from processor.common.schemas import UserContext
from processor.query_processor.acl_expr import build_filter_expr, can_access
from utils.auth_utils import (
    hash_password, verify_password, create_token, decode_token,
    create_file_ticket, verify_file_ticket, is_locked, register_login_failure,
    reset_login_failures, get_user_context, authenticate,
)


def test_error_codes_cover_expected_e_cases():
    assert ERROR_TO_E_CASE[SCANNED_PDF_UNSUPPORTED] == "E15"
    assert ERROR_TO_E_CASE[AUTH_INVALID] == "E1"
    err = KBError(MANIFEST_INVALID, "bad", detail={"errors": ["x"]})
    assert err.to_dict()["code"] == MANIFEST_INVALID


def test_password_hash_and_verify():
    stored = hash_password("Test@12345", iterations=1000)
    assert stored.startswith("pbkdf2_sha256$1000$")
    assert verify_password("Test@12345", stored) is True
    assert verify_password("wrong", stored) is False
    assert verify_password("x", "garbage") is False


def test_users_yaml_and_auth():
    user = get_user_context("u_eng")
    assert user is not None and user.department == "设备部" and "ENGINEER" in user.roles
    assert get_user_context("u_hr").roles == ["HR"]
    assert authenticate("u_eng", "Test@12345") is not None
    assert authenticate("u_eng", "bad") is None
    assert authenticate("nobody", "Test@12345") is None


def test_jwt_and_ticket():
    token, ttl = create_token("u_op")
    assert ttl > 0 and decode_token(token) == "u_op"
    assert decode_token(token + "x") is None
    ticket, ttl2 = create_file_ticket("u_eng", "SYN-001")
    assert ttl2 > 0 and verify_file_ticket(ticket) == ("u_eng", "SYN-001")
    assert verify_file_ticket(ticket + "bad") is None
    assert verify_file_ticket("not-a-ticket") is None


def test_login_lock():
    name = "lock_test_user"
    reset_login_failures(name)
    assert is_locked(name) == 0
    for _ in range(4):
        assert register_login_failure(name) == 0
    assert register_login_failure(name) > 0  # 第 5 次触发锁定
    assert is_locked(name) > 0
    reset_login_failures(name)
    assert is_locked(name) == 0


def test_acl_expr_milvus_and_vectordb():
    eng = UserContext(user_id="u_eng", name="张工", department="设备部", roles=["ENGINEER"])
    expr = build_filter_expr(eng, ["贴片机 SMT-800"], "milvus")
    assert 'status == "active"' in expr
    assert 'ARRAY_CONTAINS(acl_roles, "ALL")' in expr
    assert 'ARRAY_CONTAINS(acl_roles, "ENGINEER")' in expr
    assert 'ARRAY_CONTAINS(acl_departments, "设备部")' in expr
    assert 'ARRAY_CONTAINS(equipment_model, "贴片机 SMT-800")' in expr
    vexpr = build_filter_expr(eng, [], "tencent_vectordb")
    assert 'status = "active"' in vexpr and "acl_roles like" in vexpr
    with pytest.raises(KBError):
        build_filter_expr(eng, [], "unknown_store")


def test_can_access():
    hr = UserContext(user_id="u_hr", name="赵", department="人力资源部", roles=["HR"])
    op = UserContext(user_id="u_op", name="李", department="生产部", roles=["OPERATOR"])
    assert can_access(["HR", "MANAGER"], [], hr) is True
    assert can_access(["HR", "MANAGER"], [], op) is False
    assert can_access(["ALL"], [], op) is True
    assert can_access(["X"], ["生产部"], op) is True
