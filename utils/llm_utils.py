"""LLM 客户端工具（llm_utils）。

沿用骨架：langchain_openai.ChatOpenAI 指向腾讯云混元 OpenAI 兼容端点；
新增 timeout 参数（改写 1.5s / HyDE 4.0s / 生成首包 10s 等由调用方传入）与 max_retries=0（重试由业务控制）。
支持 LLM_REASONING_EFFORT（默认 none：经 extra_body 传 reasoning_effort=none 关闭 TokenHub 推理模型的思考链，显著降低首字延迟）。
"""
from __future__ import annotations  # 延迟类型解析

from typing import Optional  # 类型注解

from langchain_openai import ChatOpenAI  # OpenAI 兼容 Chat 客户端

from config.lm_config import lm_config  # LLM 配置（base_url / api_key / model / temperature）

_llm_client_cache: dict[tuple, ChatOpenAI] = {}  # 客户端缓存（按 模型+json_mode+timeout 维度）


def get_llm_client(  # 获取（带缓存的）LLM 客户端
    model: Optional[str] = None,  # 模型名（默认取配置 LLM_DEFAULT_MODEL）
    json_mode: bool = False,  # 是否要求 JSON 输出
    timeout: Optional[float] = None,  # 请求超时（秒）；None 用客户端默认
    max_retries: int = 0,  # SDK 层重试次数（默认 0，重试逻辑由业务控制）
) -> ChatOpenAI:  # 返回 ChatOpenAI 实例
    m = model or lm_config.llm_model  # 未指定则用默认模型
    effort = (lm_config.reasoning_effort or "").strip()  # 推理档位（none 表示关闭思考，降低首字延迟）
    key = (m, json_mode, timeout, max_retries, effort)  # 缓存键（含推理档位）
    if key in _llm_client_cache:  # 已缓存则复用
        return _llm_client_cache[key]  # 返回缓存实例
    model_kwargs: dict = {}  # 传给模型服务的额外参数
    if json_mode:  # 需要 JSON 输出时
        model_kwargs["response_format"] = {"type": "json_object"}  # OpenAI 兼容 json_object 模式
    extra_body: dict = {}  # 透传到请求体的扩展参数（TokenHub 的 reasoning_effort 等）
    if effort and effort.lower() not in ("default", "auto"):  # 显式配置推理档位（如 none / low / high）
        extra_body["reasoning_effort"] = effort  # 关闭/调整思考链；none 时 hy4-flash 不输出 reasoning_content
    client = ChatOpenAI(  # 构造客户端
        model=m,  # 模型名
        temperature=lm_config.llm_temperature,  # 低温度（默认 0.1）
        base_url=lm_config.base_url,  # 混元 OpenAI 兼容端点
        api_key=lm_config.api_key,  # API Key
        model_kwargs=model_kwargs,  # 额外参数
        extra_body=extra_body or None,  # 扩展参数（空则不传）
        timeout=timeout,  # 请求超时
        max_retries=max_retries,  # SDK 重试次数
    )
    _llm_client_cache[key] = client  # 写入缓存
    return client  # 返回客户端


def reset_llm_cache() -> None:  # 清空客户端缓存（测试换环境变量时用）
    _llm_client_cache.clear()  # 直接清空字典


__all__ = ["get_llm_client", "reset_llm_cache"]  # 对外导出
