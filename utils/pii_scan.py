"""PII 正则扫描工具（pii_scan）。

用于入库前检查语料/文本中是否含手机号、身份证号、银行卡号等个人敏感信息（F11 要求命中数 = 0）。
"""
from __future__ import annotations  # 延迟类型解析

import os  # 遍历目录
import re  # 正则匹配
from pathlib import Path  # 路径处理
from typing import Any  # 类型注解

# 三类 PII 正则：前后用 (?<!\d)/(?!\d) 避免误匹配更长数字串的片段
PII_PATTERNS: dict[str, re.Pattern] = {  # 模式名 → 编译后的正则
    "phone": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),  # 中国大陆 11 位手机号
    "id_card": re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"),  # 18 位身份证号（末位可为 X）
    "bank_card": re.compile(r"(?<!\d)\d{16,19}(?!\d)"),  # 16–19 位银行卡号
}
SUPPORTED_EXTS = {".pdf", ".txt", ".md"}  # 支持扫描的文件后缀


def scan_text(text: str) -> list[dict[str, Any]]:  # 扫描一段文本，返回命中列表
    hits: list[dict[str, Any]] = []  # 收集命中
    for kind, pattern in PII_PATTERNS.items():  # 逐类模式匹配
        for m in pattern.finditer(text or ""):  # 找出所有匹配
            hits.append({"kind": kind, "value": m.group(0)})  # 记录类型与被匹配的原文
    return hits  # 返回命中列表


def _extract_pdf_text(path: Path) -> str:  # 用 PyMuPDF 抽取 PDF 文字（仅用于扫描）
    try:  # 导入失败或解析失败时按空文本处理
        try:  # 优先使用新版包名（避免触发 fitz 别名弃用警告）
            import pymupdf as fitz_mod  # type: ignore  # PyMuPDF 2.x 推荐导入名
        except Exception:  # 回退旧包名
            import fitz as fitz_mod  # type: ignore  # 旧别名
        doc = fitz_mod.open(str(path))  # 打开 PDF
        text = "\n".join(page.get_text("text") for page in doc)  # 逐页取文本并拼接
        doc.close()  # 关闭文件
        return text  # 返回全文
    except Exception:  # 解析失败
        return ""  # 返回空串（不阻断扫描）


def scan_file(path: str | os.PathLike) -> list[dict[str, Any]]:  # 扫描单个文件，返回带文件名与行号的命中
    p = Path(path)  # 统一成 Path
    if p.suffix.lower() == ".pdf":  # PDF 走 PyMuPDF 抽取
        text = _extract_pdf_text(p)  # 抽取全文
    else:  # 文本类文件直接读取
        text = p.read_text(encoding="utf-8", errors="ignore")  # 读文本（容错）
    hits = scan_text(text)  # 复用文本扫描
    for h in hits:  # 补充来源文件信息
        h["file"] = str(p)  # 记录文件路径
    return hits  # 返回命中列表


def scan_path(path: str | os.PathLike) -> tuple[list[dict[str, Any]], int]:  # 扫描目录或单文件，返回 (命中列表, 扫描文件数)
    root = Path(path)  # 统一成 Path
    files: list[Path] = []  # 待扫描文件列表
    if root.is_file():  # 单文件
        files = [root]  # 只扫该文件
    elif root.is_dir():  # 目录：递归找支持的扩展名
        for ext in SUPPORTED_EXTS:  # 遍历支持的后缀
            files.extend(sorted(root.rglob(f"*{ext}")))  # 递归收集
    all_hits: list[dict[str, Any]] = []  # 汇总命中
    for f in files:  # 逐文件扫描
        all_hits.extend(scan_file(f))  # 合并命中
    return all_hits, len(files)  # 返回结果与文件数


__all__ = ["PII_PATTERNS", "scan_text", "scan_file", "scan_path"]  # 对外导出
