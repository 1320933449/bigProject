"""LLM 配置（lm_config）：OpenAI 兼容端点、模型名、温度与推理档位。"""
import os  # 读取环境变量
from dataclasses import dataclass  # 数据类

from dotenv import load_dotenv  # 加载 .env

load_dotenv(override=True)  # .env 优先于系统已有环境变量（避免旧 OPENAI_API_KEY 遮蔽项目配置）


@dataclass
class LLMConfig:  # LLM 配置容器
    base_url: str  # OpenAI 兼容端点（TokenHub / 混元）
    api_key: str  # API Key
    vl_model: str  # 视觉模型（骨架遗留，占位）
    llm_model: str  # 默认对话模型
    item_model: str  # 商品名识别模型（骨架遗留，占位）
    llm_temperature: float  # 采样温度（≤0.2，降低随机性）
    reasoning_effort: str = "none"  # 推理档位：TokenHub 的 hy4-flash 传 "none" 关闭思考（首字 ~0.6s）；留空/不传则按模型默认思考


lm_config = LLMConfig(  # 全局单例
    base_url=os.getenv("OPENAI_API_BASE"),  # 端点地址
    api_key=os.getenv("OPENAI_API_KEY"),  # API Key
    vl_model=os.getenv("VL_MODEL"),  # 视觉模型占位
    llm_model=os.getenv("LLM_DEFAULT_MODEL"),  # 默认模型名
    item_model=os.getenv("ITEM_MODEL"),  # 商品名模型占位
    # T0.4 最小适配：未配置 LLM_DEFAULT_TEMPERATURE 时使用默认 0.1（完整配置重构见 T0.5）
    llm_temperature=float(os.getenv("LLM_DEFAULT_TEMPERATURE", "0.1")),  # 温度默认 0.1
    reasoning_effort=(os.getenv("LLM_REASONING_EFFORT", "none") or "").strip(),  # 推理档位默认 none（关闭思考，满足 HyDE 超时与首字预算）
)
