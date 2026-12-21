import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv(override=True)  # .env 优先于系统已有环境变量（避免旧 OPENAI_API_KEY 遮蔽项目配置）


@dataclass
class LLMConfig:
    base_url: str
    api_key: str
    vl_model: str
    llm_model: str
    item_model: str
    llm_temperature: float


lm_config = LLMConfig(
    base_url=os.getenv("OPENAI_API_BASE"),
    api_key=os.getenv("OPENAI_API_KEY"),
    vl_model=os.getenv("VL_MODEL"),
    llm_model=os.getenv("LLM_DEFAULT_MODEL"),
    item_model=os.getenv("ITEM_MODEL"),
    # T0.4 最小适配：未配置 LLM_DEFAULT_TEMPERATURE 时使用默认 0.1（完整配置重构见 T0.5）
    llm_temperature=float(os.getenv("LLM_DEFAULT_TEMPERATURE", "0.1")),
)
