"""文档清单写回工具（manifest_writer.py，PRD v0.17 §5.3.3）。

职责：审核通过新版本/新文档时，程序自动更新 manifests/docs.yaml：
- 同一 doc_id 的旧现行版本状态 现行 → 作废；
- 追加新版本条目（status=现行，supersedes=旧现行版本号或 None）；
- 写入后立即调用 validate_manifest 校验；失败则回滚原始文件内容。
说明：使用 PyYAML 重写文件（会丢失原文件内的行尾注释，文件头统一重写为规范注释）；
如需保留注释可后续改用 ruamel.yaml。所有写操作通过原子替换（临时文件 + os.replace）。
"""
from __future__ import annotations  # 延迟类型解析

import os  # 生成临时文件名
from pathlib import Path  # 路径处理
from typing import Any, Optional  # 类型注解

import yaml  # YAML 读写

from config.app_config import app_config  # 默认 manifest 路径
from processor.common.constants import DOC_STATUS_CURRENT, DOC_STATUS_RETIRED  # 状态常量
from processor.common.error_codes import KBError, MANIFEST_INVALID, VERSION_CONFLICT  # 错误码

MANIFEST_HEADER = (  # 重写 manifest 时统一写入的文件头注释
    "# 文档清单（manifests/docs.yaml）\n"
    "# 说明：同一 doc_id 可有多个版本记录（现行/作废）；同一 doc_id 至多一个现行版本；\n"
    "#       version 必须非空且在 doc_id 内唯一；ACL 必填（全员可读填 [ALL]）。\n"
    "#       管理页审核通过后由系统自动更新本文件（旧版置作废、新版登记现行）。\n"
    "# docs:\n"
)
DOC_FIELD_ORDER = [  # 写回时每条记录的字段顺序（与 PRD §5.1.3 一致）
    "doc_id", "title", "version", "status", "effective_date", "supersedes",  # 基本标识与版本
    "equipment_model", "department", "contact", "category",  # 归属与分类
    "allowed_roles", "allowed_departments", "file_path", "source",  # 权限与文件
    "version_label", "version_source",  # 版本原始标签与来源（可选，PRD v0.18 方案 B）
]


def manifest_path_of(manifest_path: Optional[str] = None) -> Path:  # 解析 manifest 路径（默认取配置）
    return Path(manifest_path or app_config.manifest_path)  # 返回 Path


def snapshot_manifest(manifest_path: Optional[str] = None) -> str:  # 读取 manifest 原始文本（用于失败回滚）
    path = manifest_path_of(manifest_path)  # 路径
    return path.read_text(encoding="utf-8") if path.exists() else ""  # 不存在返回空串


def restore_manifest(raw_text: str, manifest_path: Optional[str] = None) -> None:  # 回滚 manifest 到快照文本
    path = manifest_path_of(manifest_path)  # 路径
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")  # 临时文件
    tmp.write_text(raw_text, encoding="utf-8")  # 写临时文件
    os.replace(tmp, path)  # 原子替换


def _load_docs(manifest_path: Optional[str] = None) -> list[dict[str, Any]]:  # 读取 manifest 的 docs 列表
    path = manifest_path_of(manifest_path)  # 路径
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {} if path.exists() else {}  # 解析 YAML
    docs = data.get("docs") if isinstance(data, dict) else None  # 取 docs
    return list(docs) if isinstance(docs, list) else []  # 返回列表（异常结构返回空）


def _ordered_entry(entry: dict[str, Any]) -> dict[str, Any]:  # 按固定字段顺序整理一条登记（过滤未知字段）
    return {k: entry.get(k) for k in DOC_FIELD_ORDER if k in entry}  # 保留契约字段并排序


def _dump_manifest(docs: list[dict[str, Any]], manifest_path: Optional[str] = None) -> str:  # 序列化为 YAML 文本
    body = yaml.safe_dump({"docs": [_ordered_entry(d) for d in docs]}, allow_unicode=True, sort_keys=False, default_flow_style=False)  # 生成 YAML 正文
    return MANIFEST_HEADER.replace("# docs:\n", "") + body  # 拼接头部注释与正文


def write_manifest_docs(docs: list[dict[str, Any]], manifest_path: Optional[str] = None) -> None:  # 原子写入 manifest 并校验
    path = manifest_path_of(manifest_path)  # 路径
    raw_before = snapshot_manifest(manifest_path)  # 备份原文本
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")  # 临时文件
    tmp.write_text(_dump_manifest(docs, manifest_path), encoding="utf-8")  # 写临时文件
    os.replace(tmp, path)  # 原子替换
    try:  # 写入后立即整批校验（E17）
        from processor.import_processor.validators.manifest_validator import validate_manifest  # 延迟导入避免循环
        validate_manifest(str(path))  # 校验失败会抛 KBError
    except Exception as exc:  # 校验失败：回滚
        restore_manifest(raw_before, manifest_path)  # 恢复原内容
        if isinstance(exc, KBError):  # 已是业务错误
            raise  # 透传（包含具体字段问题）
        raise KBError(MANIFEST_INVALID, f"写回 manifest 后校验失败：{exc}") from exc  # 包装 E17


def register_new_version(  # 审核通过后更新 manifest：旧现行置作废 + 追加新现行条目
    new_entry: dict[str, Any],  # 新版本登记（字段与 DocMeta 一致）
    manifest_path: Optional[str] = None,  # manifest 路径（默认配置）
) -> Optional[str]:  # 返回被替代的旧现行版本号（新文档返回 None）
    path = manifest_path_of(manifest_path)  # 路径
    docs = _load_docs(manifest_path)  # 读取全部条目
    doc_id = str(new_entry.get("doc_id") or "").strip()  # 文档编号
    version = str(new_entry.get("version") or "").strip()  # 新版本号（已由调用方校验非空）
    old_current: Optional[str] = None  # 旧现行版本号
    for item in docs:  # 查找同 doc_id 旧现行版本
        if str(item.get("doc_id") or "") == doc_id and item.get("status") == DOC_STATUS_CURRENT:  # 命中旧现行
            if str(item.get("version") or "").strip() == version:  # 同版本重复登记
                raise KBError(VERSION_CONFLICT, f"{doc_id} 版本 {version} 已存在且为现行版（同版本不覆盖）")  # E20
            item["status"] = DOC_STATUS_RETIRED  # 旧版本置作废（归档保留在 manifest 供审计）
            old_current = str(item.get("version") or "")  # 记录被替代版本
    for item in docs:  # 版本唯一性最终检查（含作废版本）
        if str(item.get("doc_id") or "") == doc_id and str(item.get("version") or "").strip() == version:  # 同版本已存在
            raise KBError(VERSION_CONFLICT, f"{doc_id} 版本 {version} 已存在（同版本不覆盖）")  # E20
    entry = dict(new_entry)  # 复制新条目
    entry["status"] = DOC_STATUS_CURRENT  # 新版本登记为现行
    entry["supersedes"] = old_current if old_current else entry.get("supersedes")  # 替代旧现行版本（新文档保留 None）
    docs.append(_ordered_entry(entry))  # 追加到清单末尾
    write_manifest_docs(docs, manifest_path)  # 原子写入并校验（失败自动回滚）
    return old_current  # 返回旧现行版本号


__all__ = [  # 对外导出
    "snapshot_manifest", "restore_manifest", "write_manifest_docs", "register_new_version",
]
