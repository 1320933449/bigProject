"""腾讯云 API 3.0 调用工具（TC3-HMAC-SHA256 签名，标准库实现，无需额外 SDK）。

当前仅用于知识引擎原子能力 RunRerank（lkeap.tencentcloudapi.com）；不依赖 tencentcloud-sdk-python。
"""
from __future__ import annotations  # 延迟类型解析

import datetime  # 生成 UTC 日期
import hashlib  # SHA-256 哈希
import hmac  # HMAC-SHA256 签名
import json  # JSON 编解码
import time  # 生成时间戳

import requests  # 发送 HTTPS 请求


def _hmac_sha256(key: bytes, msg: str) -> bytes:  # 计算 HMAC-SHA256 摘要（返回字节）
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()  # 标准 HMAC 计算


def _sha256_hex(data: bytes) -> str:  # 计算 SHA-256 并返回十六进制小写串
    return hashlib.sha256(data).hexdigest()  # 十六进制编码


def tc3_request(  # 发送一次腾讯云 API 3.0 POST 请求并返回 Response 字典
    *,
    host: str,  # 接口域名（如 lkeap.tencentcloudapi.com）
    service: str,  # 服务名（如 lkeap）
    action: str,  # 接口 Action（如 RunRerank）
    version: str,  # 接口 Version（如 2024-05-22）
    region: str,  # 地域（如 ap-guangzhou）
    payload: dict,  # 请求体（JSON 可序列化字典）
    secret_id: str,  # 腾讯云 SecretId
    secret_key: str,  # 腾讯云 SecretKey
    timeout: float = 10.0,  # 请求超时（秒）
) -> dict:  # 返回值：腾讯云 Response 字段内容
    if not secret_id or not secret_key:  # 缺少凭证时直接报错
        raise RuntimeError("缺少腾讯云凭证 TENCENTCLOUD_SECRET_ID / TENCENTCLOUD_SECRET_KEY")  # 明确提示
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))  # 序列化请求体（紧凑格式）
    timestamp = int(time.time())  # 当前 Unix 时间戳（秒）
    date = datetime.datetime.fromtimestamp(timestamp, tz=datetime.timezone.utc).strftime("%Y-%m-%d")  # UTC 日期 YYYY-MM-DD
    content_type = "application/json; charset=utf-8"  # 固定内容类型
    canonical_headers = f"content-type:{content_type}\nhost:{host}\n"  # 规范请求头（按字典序）
    signed_headers = "content-type;host"  # 参与签名的头列表
    canonical_request = "\n".join([  # 拼接规范请求串
        "POST",  # HTTP 方法
        "/",  # 请求路径
        "",  # 查询串（空）
        canonical_headers,  # 规范请求头
        signed_headers,  # 签名头列表
        _sha256_hex(body.encode("utf-8")),  # 请求体哈希
    ])
    credential_scope = f"{date}/{service}/tc3_request"  # 凭证作用域
    string_to_sign = "\n".join([  # 拼接待签名字符串
        "TC3-HMAC-SHA256",  # 签名算法
        str(timestamp),  # 时间戳
        credential_scope,  # 凭证作用域
        _sha256_hex(canonical_request.encode("utf-8")),  # 规范请求哈希
    ])
    secret_date = _hmac_sha256(("TC3" + secret_key).encode("utf-8"), date)  # 派生日期密钥
    secret_service = _hmac_sha256(secret_date, service)  # 派生服务密钥
    secret_signing = _hmac_sha256(secret_service, "tc3_request")  # 派生签名密钥
    signature = hmac.new(secret_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()  # 最终签名（十六进制）
    authorization = (  # 组装 Authorization 头
        f"TC3-HMAC-SHA256 Credential={secret_id}/{credential_scope}, "  # 凭证信息
        f"SignedHeaders={signed_headers}, Signature={signature}"  # 签名信息
    )
    headers = {  # 组装 HTTP 请求头
        "Authorization": authorization,  # 鉴权头
        "Content-Type": content_type,  # 内容类型
        "Host": host,  # 主机名（参与签名）
        "X-TC-Action": action,  # 接口名
        "X-TC-Timestamp": str(timestamp),  # 时间戳
        "X-TC-Version": version,  # 接口版本
        "X-TC-Region": region,  # 地域
    }
    resp = requests.post(f"https://{host}", headers=headers, data=body.encode("utf-8"), timeout=timeout)  # 发送 POST 请求
    resp.raise_for_status()  # 非 2xx 抛异常
    data = resp.json()  # 解析 JSON 响应
    response = data.get("Response", {})  # 取 Response 主体
    if "Error" in response:  # 业务错误
        err = response["Error"]  # 错误详情
        raise RuntimeError(f"腾讯云接口 {action} 失败：{err.get('Code')} {err.get('Message')}")  # 抛出可读异常
    return response  # 返回业务字段


def run_rerank_api(  # 调用知识引擎原子能力 RunRerank（返回原始分列表）
    *,
    query: str,  # 查询文本（rewritten_query）
    docs: list[str],  # 候选文档文本列表（已按总长预算截断，最多 60 条）
    model: str,  # 模型名（lke-reranker-base）
    region: str,  # 地域（ap-guangzhou / ap-beijing）
    secret_id: str,  # 腾讯云 SecretId
    secret_key: str,  # 腾讯云 SecretKey
    timeout: float,  # 超时（秒）
) -> list[float]:  # 返回与 docs 顺序一致的原始分列表
    response = tc3_request(  # 发送 RunRerank 请求
        host="lkeap.tencentcloudapi.com",  # LKEAP 域名
        service="lkeap",  # 服务名
        action="RunRerank",  # 接口 Action
        version="2024-05-22",  # 接口版本
        region=region,  # 地域
        payload={"Query": query, "Docs": docs, "Model": model},  # 请求体：查询 + 文档 + 模型
        secret_id=secret_id,  # 凭证
        secret_key=secret_key,  # 凭证
        timeout=timeout,  # 超时
    )
    scores = response.get("ScoreList")  # RunRerank 返回的分数数组
    if not isinstance(scores, list) or len(scores) != len(docs):  # 校验返回与输入一一对应
        raise RuntimeError(f"RunRerank 返回异常：ScoreList 长度不符（{scores}）")  # 明确报错
    return [float(s) for s in scores]  # 统一转成 float 列表


__all__ = ["tc3_request", "run_rerank_api"]  # 对外导出
