"""解析器公共基类与异常（parsers/base.py）。

本期只实现本地 PyMuPDF 文本型 PDF 解析（无 OCR）；ParseError 统一携带错误码（E15/E16）。
"""
from __future__ import annotations  # 延迟类型解析

from processor.common.error_codes import KBError  # 统一业务错误基类


class ParseError(KBError):  # 解析阶段错误（继承 KBError，便于服务层统一转错误码）
    pass  # 无需额外字段：code / message / detail 均由 KBError 提供


__all__ = ["ParseError"]  # 对外导出
