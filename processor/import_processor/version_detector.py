"""文档版本/编号/标题自动识别（version_detector.py，PRD v0.18 上传版本候选提取）。

策略（用户确认方案 B：系统自动提取候选 + 识别不到时手工填写）：
1) 文件名：<doc_id>-v<version>.pdf 等命名规范（复用 upload_manager 的正则思路，本模块不反向依赖 upload_manager）；
2) PDF 封面/前 3 页文字（本地 PyMuPDF 只读前 3 页，不写缓存）：
   - 版本关键词行：版本号/版本/版次/修订号/Rev/Revision/Ver/Version；支持数字点（V2.0）、第X版（第2版 → 2.0）、字母版次（Rev.B → 只记录 version_label，需人工填数字版本）
   - 文件编号/受控编号：用于匹配已有文档 doc_id
   - 生效日期/实施日期/发布日期
   - 标题候选：封面第一行有效文字（用于相似度匹配已有文档）
3) 已有文档匹配：文件编号 == doc_id、标题规范化完全/高相似度（difflib ≥ 0.75）
输出候选值 + 来源（filename / pdf_cover / title_match），识别不到返回空串，由上传人手工填写。
"""
from __future__ import annotations  # 延迟类型解析

import re  # 正则提取
from difflib import SequenceMatcher  # 标题相似度
from pathlib import Path  # 文件名处理
from typing import Any, Optional  # 类型注解

from processor.common.schemas import DocMeta  # 已有文档登记

_FILENAME_RE = re.compile(  # 文件名：<doc_id>-v<version>.pdf
    r"^(?P<doc_id>[A-Za-z]+-\d+)[_\- ]?[vV]?(?P<version>\d+(?:\.\d+)*)\.pdf$"
)
_CN_NUM = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}  # 中文数字映射
_DOC_NO_RE = re.compile(  # 文件编号/受控编号（用于匹配 doc_id）
    r"(?:文件编号|受控编号|文档编号|文件号|Document\s*No\.?|Doc\.?\s*No\.?)\s*[:：]?\s*([A-Za-z0-9][A-Za-z0-9\-_/]{2,40})", re.I
)
_DATE_RE = re.compile(  # 生效/实施/发布日期
    r"(?:生效日期|实施日期|发布日期)\s*[:：]?\s*(\d{4})\s*[-年./]\s*(\d{1,2})\s*[-月./]\s*(\d{1,2})"
)
_VERSION_KW_RE = re.compile(  # 版本关键词：版本号/版本/版次/修订号/Rev/Revision/Ver/Version
    r"(?:版本号|版本|版次|修订号|修订版本|Rev(?:ision)?|Ver(?:sion)?)\s*[:：=]?\s*"
    r"(Rev\.?\s*[A-Z](?:/\d+)?|[vV]?\d+(?:\.\d+)+|[A-Z](?:/\d+)?|第[一二三四五六七八九十\d]+版|0\d|[1-9]\d?|[A-Za-z]?\d+(?:\.\d+)+)", re.I
)
_CN_EDITION_RE = re.compile(r"第\s*([一二三四五六七八九十\d]+)\s*版")  # 第X版
_REV_DOT_RE = re.compile(r"Rev\.?\s*[:：]?\s*([A-Z](?:/\d+)?)", re.I)  # Rev.B / Rev.B/0 形式（字母版次）


def _cn_to_int(text: str) -> Optional[int]:  # 中文数字（1–99）转整数
    s = str(text or "").strip()  # 去空白
    if s.isdigit():  # 阿拉伯数字
        return int(s)  # 直接转
    if s in _CN_NUM:  # 单个中文数字
        return _CN_NUM[s]  # 映射
    if "十" in s:  # 十几 / 几十
        left, _, right = s.partition("十")  # 拆成十位与个位
        tens = _CN_NUM.get(left, 1) if left else 1  # 十位（空表示 10–19）
        ones = _CN_NUM.get(right, 0) if right else 0  # 个位
        return tens * 10 + ones  # 组合
    return None  # 无法解析


def _extract_first_pages(data: bytes, max_pages: int = 3) -> list[str]:  # 用本地 PyMuPDF 读取 PDF 前 3 页文字
    if not data:  # 空内容
        return []  # 返回空
    try:  # 延迟导入 PyMuPDF（兼容新旧包名）
        try:  # 优先新包名
            import pymupdf as fitz_mod  # type: ignore  # PyMuPDF 2.x
        except Exception:  # 回退旧名
            import fitz as fitz_mod  # type: ignore  # 旧别名
        doc = fitz_mod.open(stream=data, filetype="pdf")  # 从内存打开 PDF
        pages: list[str] = []  # 页文本列表
        for i in range(min(doc.page_count, max_pages)):  # 只读前 max_pages 页
            pages.append(doc.load_page(i).get_text("text") or "")  # 抽取纯文本
        doc.close()  # 关闭文档
        return pages  # 返回页文本
    except Exception:  # 非有效 PDF / 加密等
        return []  # 返回空（由调用方转手工填写）


def _normalize_title(text: str) -> str:  # 标题规范化（去空白/标点/版本日期后缀，便于相似度比较）
    s = re.sub(r"[\s\-_—（）()【】\[\]《》:：/\\]+", "", str(text or ""))  # 去分隔符与空白
    s = re.sub(r"(v|V|rev\.?|版本|版次)?\d+(\.\d+)*$", "", s, flags=re.I)  # 去尾部版本号
    s = re.sub(r"\d{4}[-年./]?\d{1,2}[-月./]?\d{1,2}日?", "", s)  # 去尾部日期
    return s.lower()  # 小写返回


def _normalize_version_value(raw: str) -> tuple[str, str]:  # 规范化版本值 → (可比较 version, 原始 label)
    text = str(raw or "").strip()  # 去空白
    if not text:  # 空
        return "", ""  # 空
    m = re.match(r"^[vV]?(\d+(?:\.\d+)+)$", text)  # 数字点（V2.0 / 2.0）
    if m:  # 数字点格式
        return m.group(1), text  # 版本号 / 标签
    m = re.match(r"^(?:第)?([一二三四五六七八九十\d]+)版?$", text)  # 第2版 / 2 / 二版
    if m:  # 中文/数字版次
        n = _cn_to_int(m.group(1))  # 转整数
        if n is not None:  # 解析成功
            return (f"{n}.0" if "." not in str(n) else str(n)), text  # 2 → 2.0
    if re.match(r"^Rev\.?\s*[A-Z](?:/\d+)?$", text, re.I):  # Rev.B / Rev.B/0：只保留 label，需人工填数字版本
        return "", text  # 不自动转换
    if re.match(r"^[A-Z](?:/\d+)?$", text, re.I):  # 字母版次 B / B/0：只保留 label，需人工填数字版本
        return "", text  # 不自动转换
    m = re.match(r"^(\d+(?:\.\d+)*)$", text)  # 其他纯数字/数字点（如 02）
    if m:  # 纯数字
        return m.group(1), text  # 直接用
    return "", text  # 无法规范化 → 仅作 label


def detect_text_fields(pages: list[str]) -> dict[str, Any]:  # 从封面/前几页文字提取版本、文件编号、日期、标题候选
    text = "\n".join(pages or [])  # 合并前几页文字
    version, version_label, version_source = "", "", ""  # 版本候选
    for m in _VERSION_KW_RE.finditer(text):  # 逐条匹配版本关键词行
        val = m.group(1).strip()  # 原始值
        if re.match(r"^(?:\d{4}[-年./]\d{1,2})", val):  # 形如年份日期的不当版本
            continue  # 跳过
        v, label = _normalize_version_value(val)  # 规范化候选
        if v:  # 找到可用的数字版本
            version, version_label, version_source = v, label, "pdf_cover"  # 采用第一个命中
            break  # 结束（封面/页眉首个版本声明最可信）
        if label and not version_label:  # 字母版次：只记录 label
            version_label = label  # 记录原始标签
    if not version and not version_label:  # 仍无版本：尝试 Rev.B 形式
        m = _REV_DOT_RE.search(text)  # 查找 Rev.B
        if m:  # 命中
            version_label = m.group(0).strip()  # 记录原始标签（如 Rev.B）
    if not version:  # 关键词未拿到数字版本，再尝试“第X版”
        m = _CN_EDITION_RE.search(text)  # 查找 第X版
        if m:  # 命中
            n = _cn_to_int(m.group(1))  # 转整数
            if n is not None:  # 成功
                version, version_label, version_source = f"{n}.0", m.group(0), "pdf_cover"  # 例如 第2版 → 2.0
    doc_no = ""  # 文件编号候选
    m = _DOC_NO_RE.search(text)  # 查找文件编号
    if m:  # 命中
        doc_no = m.group(1).strip()  # 取值
    effective_date = ""  # 生效日期候选
    m = _DATE_RE.search(text)  # 查找生效日期
    if m:  # 命中
        effective_date = f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"  # 规范 YYYY-MM-DD
    title = ""  # 标题候选
    for line in (pages[0].splitlines() if pages else []):  # 封面第一页逐行
        s = line.strip()  # 去空白
        if len(s) < 4 or len(s) > 40:  # 太短/太长不像标题
            continue  # 跳过
        if re.search(r"(文件编号|受控编号|版本|版次|生效日期|发布日期|第\s*\d+\s*页|共\s*\d+\s*页|Page)", s, re.I):  # 非标题行
            continue  # 跳过
        title = s  # 取第一行有效标题
        break  # 结束
    return {  # 返回候选字段
        "version": version,  # 可比较版本号（数字点）
        "version_label": version_label,  # 原始版本写法/标签
        "version_source": version_source,  # 版本来源（pdf_cover / ""）
        "doc_no": doc_no,  # 文件编号
        "effective_date": effective_date,  # 生效日期
        "title": title,  # 标题候选
    }


def detect_upload_candidates(filename: str, data: bytes, metas: list[DocMeta]) -> dict[str, Any]:  # 综合文件名 + PDF 封面 + 已有文档匹配
    name = Path(str(filename or "")).name  # 只取文件名
    fn_doc, fn_ver = "", ""  # 文件名解析结果
    m = _FILENAME_RE.match(name)  # 匹配命名规范
    if m:  # 命中
        fn_doc, fn_ver = m.group("doc_id").upper(), m.group("version")  # 取 doc_id 与版本
    pages = _extract_first_pages(data, max_pages=3)  # 读前 3 页文字
    fields = detect_text_fields(pages)  # 封面文字提取
    doc_id, doc_id_source, matched_title = fn_doc, ("filename" if fn_doc else ""), ""  # doc_id 候选与来源
    existing = next((x for x in metas if x.doc_id == fn_doc), None) if fn_doc else None  # 文件名 doc_id 是否已存在
    if existing is not None:  # 已存在
        matched_title = existing.title  # 已有标题
    if not doc_id and fields["doc_no"]:  # 文件名没有 doc_id，尝试用文件编号匹配
        upper = fields["doc_no"].upper()  # 大写比较
        hit = next((x for x in metas if x.doc_id.upper() == upper), None)  # 直接匹配 doc_id
        if hit is None:  # 或匹配文件编号前缀（如 SYN-001-v2）
            hit = next((x for x in metas if upper.startswith(x.doc_id.upper()) or x.doc_id.upper() in upper), None)  # 前缀匹配
        if hit is not None:  # 命中
            doc_id, doc_id_source, matched_title = hit.doc_id, "pdf_doc_no", hit.title  # 采用
    title_candidate = fields["title"] or (matched_title if doc_id_source == "pdf_doc_no" else "")  # 标题候选
    if not doc_id and title_candidate:  # 仍无 doc_id：用标题相似度匹配已有文档
        norm_cand = _normalize_title(title_candidate)  # 规范化候选标题
        best: Optional[tuple[float, DocMeta]] = None  # 最佳匹配
        for meta in metas:  # 遍历已有文档（当前与历史版本）
            if meta.status != "现行":  # 只匹配现行文档标题
                continue  # 跳过历史版本
            score = SequenceMatcher(None, norm_cand, _normalize_title(meta.title)).ratio()  # 相似度
            if best is None or score > best[0]:  # 更高
                best = (score, meta)  # 记录
        if best is not None and best[0] >= 0.75:  # 高相似度阈值
            doc_id, doc_id_source, matched_title = best[1].doc_id, "title_match", best[1].title  # 候选 doc_id
    version, version_source, version_label = "", "", fields.get("version_label") or ""  # 版本候选
    if fn_ver:  # 文件名版本优先
        version, version_source = fn_ver, "filename"  # 来源 filename
    elif fields["version"]:  # 其次封面文字
        version, version_source = fields["version"], fields["version_source"] or "pdf_cover"  # 来源 pdf_cover
    message = ""  # 给管理页的提示
    if not doc_id:  # 无 doc_id 候选
        message += "未识别到文档编号（doc_id），请手工填写。 "  # 提示
    if not version:  # 无版本候选
        message += "未识别到版本号（文件名/封面均未找到），请手工填写版本号。 "  # 提示（方案 B 手工兜底）
    elif version_source == "pdf_cover":  # 封面识别成功
        message += f"已从封面识别版本号：{version}（原始标记：{version_label or version}），请确认。 "  # 提示
    return {  # 返回候选
        "doc_id": doc_id,  # 文档编号候选
        "doc_id_source": doc_id_source,  # 编号来源 filename/pdf_doc_no/title_match
        "title": title_candidate,  # 标题候选
        "existing_title": matched_title,  # 匹配到的已有文档标题
        "version": version,  # 版本候选（数字点）
        "version_label": version_label,  # 原始版本写法
        "version_source": version_source,  # filename / pdf_cover / ""
        "effective_date": fields["effective_date"],  # 生效日期候选
        "doc_no": fields["doc_no"],  # 封面文件编号
        "message": message.strip(),  # 页面提示文案
    }


__all__ = ["detect_upload_candidates", "detect_text_fields"]  # 对外导出
