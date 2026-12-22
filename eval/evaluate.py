"""RAGAS 评估脚本（eval/evaluate.py）。

用途：
1) 读取 eval/test.csv（UTF-8 BOM，列：question,ground_truth）；
2) 对每条 question 调用项目 RAG 工作流（processor/query_processor/runner.py::run_query），取得 answer 与 contexts；
3) 用 RAGAS 评估 5 项指标：Faithfulness、Answer Relevancy、Answer Correctness、Context Precision、Context Recall；
4) 输出 eval/test_result.csv（UTF-8 BOM，9 列，None/NaN 统一记 0）。

说明：
- 裁判 LLM 默认使用腾讯云 TokenHub 高阶模型 deepseek-v4-pro-0813（可用环境变量 RAGAS_JUDGE_MODEL 覆盖，需支持关闭思考）；
- 裁判 Embedding 走项目现有腾讯云 Embedding API（utils/embedding_utils._embed_dense），不走 OpenAI 默认；
- 模型与密钥来自项目 .env（config/lm_config.py、config/embedding_config.py）；
- 调用用户默认 u_eng（设备部工程师，对公开现行文档有权限），可用环境变量 EVAL_USER 覆盖。
"""
from __future__ import annotations  # 延迟类型解析

import argparse  # 命令行参数（--version 输出文件版本后缀）
import asyncio  # 异步桥接（RAGAS 异步 Embedding 接口）
import csv  # 读写 CSV
import json  # contexts 列序列化
import math  # NaN 判断
import os  # 读取环境变量
import re  # 清理回答中的 Markdown / 引用标签
import sys  # 模块搜索路径
import warnings  # 屏蔽第三方库弃用警告
from pathlib import Path  # 路径处理
from typing import Any  # 类型注解

ROOT = Path(__file__).resolve().parents[1]  # 项目根目录（c:\project2）
if str(ROOT) not in sys.path:  # 直接从 eval/ 运行时默认不含项目根
    sys.path.insert(0, str(ROOT))  # 加入搜索路径，便于 import config/utils/processor

TEST_CSV = ROOT / "eval" / "test.csv"  # 输入：RAGAS 测试集
RESULT_CSV = ROOT / "eval" / "test_result.csv"  # 输出：评估结果（UTF-8 BOM）
DETAIL_JSON = ROOT / "eval" / "test_result_detail.json"  # 输出：明细 JSON（含状态/原始 contexts 等，便于排查）
EVAL_USER = os.getenv("EVAL_USER", "u_eng")  # 调用 RAG 的用户（默认设备部工程师，公开文档可读）
JUDGE_MODEL = os.getenv("RAGAS_JUDGE_MODEL", "deepseek-v4-pro-0813")  # 裁判模型（腾讯云 TokenHub 高阶模型；可覆盖）

OUTPUT_COLUMNS = [  # 模板要求的 9 列（顺序固定）
    "question", "ground_truth", "answer", "contexts",  # 输入与 RAG 输出
    "Faithfulness", "Answer Relevancy", "Answer Correctness", "Context Precision", "Context Recall",  # RAGAS 五项
]
RAGAS_TO_COLUMN = [  # RAGAS 结果列名 → CSV 列名映射
    ("faithfulness", "Faithfulness"),  # 忠实度
    ("answer_relevancy", "Answer Relevancy"),  # 答案相关性
    ("answer_correctness", "Answer Correctness"),  # 答案正确性
    ("llm_context_precision_with_reference", "Context Precision"),  # 上下文精确率（带参考答案）
    ("context_recall", "Context Recall"),  # 上下文召回率
]


def _to_score(value: Any) -> float:  # 把单行指标值规范成 0 或保留 4 位小数的浮点数
    try:  # 尝试转 float
        v = float(value)  # 数值转换
    except Exception:  # None / 非数值
        return 0.0  # 统一记为 0
    if math.isnan(v) or math.isinf(v):  # NaN / Inf 视为无效指标
        return 0.0  # 按模板要求统一记 0
    return round(v, 4)  # 保留 4 位小数


def _clean_for_ragas(text: str) -> str:  # 送 RAGAS 前清理回答：去掉 Markdown 粗体与引用标签（避免裁判误判）
    cleaned = (text or "").replace("**", "")  # 去掉粗体标记
    cleaned = re.sub(r"\[[^\[\]\n]*第\s*\d+\s*(?:[–\-~—]\s*\d+\s*)?页\]", "", cleaned)  # 去掉 [文档名 版本 · 第X页] 引用标签
    return cleaned.strip()  # 去首尾空白


def _run_rag(question: str) -> tuple[str, list[str], str]:  # 调用项目 RAG 工作流：返回 (answer, contexts, status)
    from utils.auth_utils import get_user_context  # 读取用户上下文（实时角色/部门）
    from processor.query_processor.runner import run_query  # 完整问答工作流入口
    user = get_user_context(EVAL_USER)  # 按 users.yaml 构造当前用户
    if user is None:  # 用户不存在
        raise RuntimeError(f"用户不存在：{EVAL_USER}（检查 config/users.yaml）")  # 明确报错
    final = run_query(user, question)  # 执行：查询理解 → 双路检索 → RRF → Rerank → 证据判定 → 生成/兜底
    answer = str(final.get("answer") or "")  # 最终答案（FINAL 权威文本）
    reranked = list(final.get("reranked_docs") or [])  # 重排后保留的片段（≤5）
    contexts = [str(h.content) for h in reranked if getattr(h, "content", "")]  # 取片段正文作为检索上下文
    status = str(final.get("generation_status") or "")  # answered / fallback
    return answer, contexts, status  # 返回三元组


def _build_embeddings() -> Any:  # 构造 RAGAS 的 Embedding 适配器（走腾讯云 Embedding API）
    from ragas.embeddings.base import BaseRagasEmbeddings  # RAGAS Embedding 抽象基类
    from ragas.run_config import RunConfig  # 运行配置
    from utils.embedding_utils import _embed_dense  # 复用项目 Embedding HTTP 调用（金丝雀：内部已校验维度）
    class TokenHubEmbeddings(BaseRagasEmbeddings):  # 自定义适配器：避免 LangChain 默认 base64 编码被 TokenHub 拒绝
        run_config: RunConfig = RunConfig()  # RAGAS 需要的运行配置对象
        def embed_query(self, text: str) -> list[float]:  # 单条查询向量
            return _embed_dense([text])[0]  # 调腾讯云 Embedding API
        def embed_documents(self, texts: list[str]) -> list[list[float]]:  # 多条文档向量
            return _embed_dense(list(texts))  # 调腾讯云 Embedding API（内部已分批）
        async def aembed_query(self, text: str) -> list[float]:  # 异步单条
            return await asyncio.to_thread(self.embed_query, text)  # 线程池桥接同步调用
        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:  # 异步多条
            return await asyncio.to_thread(self.embed_documents, list(texts))  # 线程池桥接同步调用
    return TokenHubEmbeddings()  # 返回适配器实例


def _build_judge() -> Any:  # 构造 RAGAS 裁判 LLM（腾讯云 TokenHub，关闭思考）
    from config.lm_config import lm_config  # 模型端点与 Key
    from langchain_openai import ChatOpenAI  # OpenAI 兼容 Chat 客户端
    return ChatOpenAI(  # 构造裁判客户端
        model=JUDGE_MODEL,  # 裁判模型（默认 deepseek-v4-pro-0813；由环境变量 RAGAS_JUDGE_MODEL 指定）
        temperature=0,  # 裁判输出要稳定
        base_url=lm_config.base_url,  # TokenHub / 混元 OpenAI 兼容端点
        api_key=lm_config.api_key,  # API Key
        timeout=180,  # 单次裁判超时（秒）
        max_retries=0,  # 重试由 RAGAS 控制
        extra_body={"reasoning_effort": "none"},  # 关闭推理模型思考链，降低裁判耗时
    )


def main(argv: list[str] | None = None) -> int:  # 脚本入口
    global RESULT_CSV, DETAIL_JSON  # 允许按 --version 重定向输出文件名
    parser = argparse.ArgumentParser(description="RAGAS 评估脚本（eval/evaluate.py）")  # 参数解析器
    parser.add_argument("--version", default="", help="结果文件版本后缀（如 v2 → eval/test_result_v2.csv 与 test_result_detail_v2.json）")  # 版本后缀
    args = parser.parse_args(argv)  # 解析参数
    suffix = re.sub(r"[^0-9A-Za-z._-]", "", str(args.version or "").strip())  # 清洗版本后缀（防路径穿越）
    if suffix:  # 指定版本：生成带版本号的新结果文件，不覆盖旧结果
        RESULT_CSV = ROOT / "eval" / f"test_result_{suffix}.csv"  # 例如 eval/test_result_v2.csv
        DETAIL_JSON = ROOT / "eval" / f"test_result_detail_{suffix}.json"  # 例如 eval/test_result_detail_v2.json
    warnings.filterwarnings("ignore")  # 屏蔽 RAGAS / LangChain 弃用警告
    if not TEST_CSV.exists():  # 输入不存在
        print(f"测试集不存在：{TEST_CSV}")  # 提示
        return 1  # 非 0
    with TEST_CSV.open("r", encoding="utf-8-sig", newline="") as fh:  # 读取 UTF-8 BOM 的 CSV
        rows = list(csv.DictReader(fh))  # 解析为字典列表（列：question, ground_truth）
    if not rows:  # 空测试集
        print("测试集为空")  # 提示
        return 1  # 非 0

    # ===== 第一步：逐题运行 RAG 程序，取得 answer 与 contexts =====
    samples_raw: list[dict[str, Any]] = []  # 逐题原始结果
    for idx, row in enumerate(rows, start=1):  # 逐题执行
        question = str(row.get("question") or "").strip()  # 问题文本（含前缀）
        ground_truth = str(row.get("ground_truth") or "").strip()  # 金标答案
        if not question:  # 跳过空问题
            continue  # 继续
        try:  # 捕获 RAG 异常，保证整批评测不中断
            answer, contexts, status = _run_rag(question)  # 运行 RAG 工作流
        except Exception as exc:  # 运行失败
            answer, contexts, status = "", [], f"error: {type(exc).__name__}: {exc}"  # 记为错误
        samples_raw.append({"question": question, "ground_truth": ground_truth, "answer": answer, "contexts": contexts, "status": status})  # 保存
        print(f"[{idx}/{len(rows)}] rag done: status={status} contexts={len(contexts)} q={question[:24]}...", flush=True)  # 进度

    # ===== 第二步：构造 RAGAS 数据集并评估 5 项指标 =====
    try:  # 延迟导入 RAGAS（未安装时给出明确错误）
        from ragas import EvaluationDataset, SingleTurnSample, evaluate  # 评估入口与样本结构
        from ragas.llms import LangchainLLMWrapper  # LLM 包装器
        from ragas.metrics import (  # 五项指标
            AnswerCorrectness, Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy,
        )
        from ragas.run_config import RunConfig  # 并发/超时配置
    except Exception as exc:  # 未安装 ragas
        print(f"ragas 不可用：{exc}")  # 提示
        return 1  # 非 0
    rag_samples = [  # 组装 RAGAS 样本
        SingleTurnSample(  # 单轮样本
            user_input=s["question"],  # 用户问题
            response=_clean_for_ragas(s["answer"]),  # 回答（清理 Markdown / 引用标签）
            retrieved_contexts=s["contexts"] or [""],  # 检索上下文（兜底题为空时给空串占位，指标将记 0）
            reference=s["ground_truth"],  # 参考答案
        )
        for s in samples_raw  # 逐题
    ]
    metrics = [  # 指标实例（顺序与 RAGAS_TO_COLUMN 对应）
        Faithfulness(max_retries=1),  # Faithfulness
        ResponseRelevancy(strictness=1),  # Answer Relevancy（生成 1 个问题，减少耗时）
        AnswerCorrectness(max_retries=1),  # Answer Correctness（需要答案 + 参考答案 + Embedding）
        LLMContextPrecisionWithReference(max_retries=1),  # Context Precision
        LLMContextRecall(max_retries=1),  # Context Recall
    ]
    print(f"[ragas] evaluating {len(rag_samples)} samples with judge={JUDGE_MODEL} ...", flush=True)  # 进度
    try:  # 执行评估，失败不抛出
        result = evaluate(  # RAGAS 评估
            EvaluationDataset(samples=rag_samples),  # 数据集
            metrics=metrics,  # 五项指标
            llm=LangchainLLMWrapper(_build_judge()),  # 裁判 LLM（TokenHub 腾讯云）
            embeddings=_build_embeddings(),  # 裁判 Embedding（腾讯云 Embedding API）
            show_progress=False,  # 不打印进度条
            raise_exceptions=False,  # 单个样本失败返回 NaN，不中断整批
            run_config=RunConfig(max_workers=3, timeout=240),  # 并发 3、单任务超时 240s（避免裁判慢导致单题记 0）
        )
        df = result.to_pandas()  # 转 DataFrame（行顺序与输入一致）
    except Exception as exc:  # 整体失败
        print(f"ragas 评估失败：{type(exc).__name__}: {exc}")  # 打印原因
        df = None  # 标记失败，后面统一填 0

    # ===== 第三步：写 test_result.csv（UTF-8 BOM，9 列，None/NaN→0） =====
    RESULT_CSV.parent.mkdir(parents=True, exist_ok=True)  # 确保 eval 目录存在
    detail: list[dict[str, Any]] = []  # 明细记录
    with RESULT_CSV.open("w", encoding="utf-8-sig", newline="") as fh:  # 写 UTF-8 BOM CSV
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS)  # 9 列固定表头
        writer.writeheader()  # 写表头
        for i, s in enumerate(samples_raw):  # 逐题输出
            out_row: dict[str, Any] = {  # CSV 一行
                "question": s["question"],  # 问题
                "ground_truth": s["ground_truth"],  # 金标答案
                "answer": s["answer"],  # RAG 答案
                "contexts": json.dumps(s["contexts"], ensure_ascii=False),  # 上下文列表（JSON 字符串）
            }
            detail_row: dict[str, Any] = {"question": s["question"], "status": s["status"], "metrics": {}}  # 明细行
            for rag_key, col in RAGAS_TO_COLUMN:  # 逐指标取值
                val: Any = None  # 默认无值
                if df is not None and rag_key in df.columns and i < len(df):  # DataFrame 中有该列
                    val = df[rag_key].iloc[i]  # 取第 i 行
                score = _to_score(val)  # None/NaN→0，保留 4 位小数
                out_row[col] = score  # 写入 CSV 行
                detail_row["metrics"][col] = score  # 写入明细
            writer.writerow(out_row)  # 写一行结果
            detail.append(detail_row)  # 收集明细
    DETAIL_JSON.write_text(json.dumps({"judge_model": JUDGE_MODEL, "eval_user": EVAL_USER, "rows": detail}, ensure_ascii=False, indent=2), encoding="utf-8")  # 落盘明细
    # ===== 汇总打印 =====
    print(f"result -> {RESULT_CSV} (rows={len(samples_raw)})", flush=True)  # 输出路径
    if samples_raw:  # 有样本时打印各指标均值
        for _, col in RAGAS_TO_COLUMN:  # 逐指标
            vals = [d["metrics"].get(col, 0.0) for d in detail]  # 全部行
            print(f"  {col}: avg={round(sum(vals) / len(vals), 4)}", flush=True)  # 均值
    return 0  # 成功


if __name__ == "__main__":  # 直接运行脚本
    raise SystemExit(main())  # 以返回码退出
