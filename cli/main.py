"""CLI 主入口与参数解析（cli/main.py，SPEC §9）。

子命令：
  doctor | check-manifest | ingest | inspect-index | scan-pii | retrieve | ask | eval | selfcheck | loadtest
成功退出码 0；失败非 0 且输出含错误码。
"""
from __future__ import annotations  # 延迟类型解析

import argparse  # 参数解析
from typing import Callable  # 类型注解


def build_parser() -> argparse.ArgumentParser:  # 构建全部子命令与参数
    parser = argparse.ArgumentParser(prog="cli", description="半导体封测企业内部知识库 RAG 问答助手 CLI")  # 根解析器
    sub = parser.add_subparsers(dest="command", required=True)  # 子命令容器

    # ===== M0：配置与健康检查 =====
    p = sub.add_parser("doctor", help="配置与依赖服务连通性检查（脱敏输出）")  # doctor
    p.add_argument("--config-only", action="store_true", help="只检查配置项与必需文件，不访问网络")  # 仅配置检查
    p.add_argument("--json", action="store_true", help="以 JSON 输出")  # JSON 输出

    # ===== M1：manifest 校验 =====
    p = sub.add_parser("check-manifest", help="校验 manifests/docs.yaml（E17）")  # check-manifest
    p.add_argument("--manifest", default=None, help="manifest 路径（默认 manifests/docs.yaml）")  # manifest 路径
    p.add_argument("--strict", action="store_true", help="严格模式（当前与默认一致）")  # 兼容参数

    # ===== M2：离线入库 =====
    p = sub.add_parser("ingest", help="离线入库（解析 → 切块 → 向量化 → staging → active）")  # ingest
    p.add_argument("--manifest", default=None, help="manifest 路径")  # manifest 路径
    p.add_argument("--doc", nargs="+", default=None, help="只处理指定 doc_id（可多个）")  # doc_id 白名单
    p.add_argument("--all", action="store_true", help="处理 manifest 中全部现行文档（默认行为）")  # 全部
    p.add_argument("--parse-only", action="store_true", help="仅解析（不切块/不入库）")  # 仅解析
    p.add_argument("--chunk-only", action="store_true", help="仅解析+切块（不入库）")  # 仅切块
    p.add_argument("--force-reparse", action="store_true", help="忽略解析缓存重新解析")  # 强制重解析
    p.add_argument("--dry-run", action="store_true", help="干跑：解析/切块/向量化但不写索引")  # 干跑
    p.add_argument("--report", default=None, help="入库报告输出路径")  # 报告路径

    # ===== M1/M2：检视索引 =====
    p = sub.add_parser("inspect-index", help="查看索引各版本/状态统计（--init 初始化集合与 index_meta）")  # inspect-index
    p.add_argument("--init", action="store_true", help="校验/初始化 index_meta.json 并确保集合存在")  # 初始化
    p.add_argument("--doc", default=None, help="只查看指定 doc_id")  # 指定文档
    p.add_argument("--json", action="store_true", help="以 JSON 输出")  # JSON

    # ===== 语料 PII 扫描 =====
    p = sub.add_parser("scan-pii", help="对语料目录做 PII 正则扫描（手机号/身份证号/银行卡号）")  # scan-pii
    p.add_argument("--path", default="data/raw", help="扫描路径（目录或文件，默认 data/raw）")  # 扫描路径

    # ===== M4：本地检索调试 =====
    p = sub.add_parser("retrieve", help="检索调试：只跑到证据判定（不生成），打印各阶段结果")  # retrieve
    p.add_argument("--user", required=True, help="用户 ID（如 u_eng）")  # 用户
    p.add_argument("--query", required=True, help="问题文本")  # 问题
    p.add_argument("--show", default="routes,rrf,rerank,decision", help="逗号分隔：routes,rrf,rerank,decision,prompt")  # 展示项
    p.add_argument("--json", action="store_true", help="以 JSON 输出")  # JSON

    # ===== M4：本地问答调试 =====
    p = sub.add_parser("ask", help="本地问答（流式打印答案 + 引用 + 耗时）")  # ask
    p.add_argument("--user", required=True, help="用户 ID（如 u_eng）")  # 用户
    p.add_argument("--query", required=True, help="问题文本")  # 问题
    p.add_argument("--session", default=None, help="可选：已有会话 ID（读取历史用于指代改写）")  # 会话
    p.add_argument("--json", action="store_true", help="以 JSON 输出最终状态")  # JSON

    # ===== M6：离线评测 =====
    p = sub.add_parser("eval", help="离线评测：跑测试集输出指标报告")  # eval
    p.add_argument("--testset", default="eval/testset.jsonl", help="测试集 JSONL 路径")  # 测试集
    p.add_argument("--report", default=None, help="报告输出路径（JSON）")  # 报告
    p.add_argument("--user", default="u_eng", help="默认用户（测试题未给 user_id 时使用）")  # 默认用户
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 题（0 表示全部）")  # 限制题数
    p.add_argument("--ablation", action="store_true", help="四组检索消融：仅稠密 / 稠密+稀疏 / +HyDE / +Rerank")  # 消融
    p.add_argument("--calibrate-threshold", action="store_true", help="阈值标定：关闭阈值收集全部重排原始分并网格搜索最优 RERANK_SCORE_THRESHOLD")  # 标定
    p.add_argument("--no-ragas", action="store_true", help="跳过 RAGAS 四项（调试用；默认有 ragas 即执行）")  # 跳过 RAGAS

    # ===== M7：云上/本地全链路自检 =====
    p = sub.add_parser("selfcheck", help="冷启动自检：健康检查 → 登录 → 未登录 401 → 提问 → SSE → 引用校验")  # selfcheck
    p.add_argument("--base-url", default="http://127.0.0.1:8001", help="检索服务地址")  # 服务地址
    p.add_argument("--user", default="u_eng", help="登录用户名")  # 用户名
    p.add_argument("--password", default="Test@12345", help="登录口令（合成测试账号默认口令）")  # 口令
    p.add_argument("--query", default="贴片机报 E01 报警怎么处理", help="自检提问")  # 问题

    # ===== M5/M7：并发压测 =====
    p = sub.add_parser("loadtest", help="并发压测：登录→会话→提问→读 SSE，统计首字/完整延迟")  # loadtest
    p.add_argument("--base-url", default="http://127.0.0.1:8001", help="检索服务地址")  # 服务地址
    p.add_argument("--user", default="u_eng", help="登录用户名")  # 用户名
    p.add_argument("--password", default="Test@12345", help="登录口令")  # 口令
    p.add_argument("--query", default="贴片机报 E01 报警怎么处理", help="提问文本")  # 问题
    p.add_argument("--concurrency", type=int, default=2, help="并发数")  # 并发
    p.add_argument("--requests", type=int, default=10, help="总请求数")  # 总请求数
    p.add_argument("--report", default=None, help="压测报告 JSON 输出路径")  # 报告

    return parser  # 返回解析器


def _dispatch(name: str) -> Callable:  # 延迟加载子命令实现（避免无关模块导入失败影响 --help）
    if name in ("doctor", "check-manifest", "ingest", "inspect-index", "scan-pii"):  # 数据侧命令
        from cli import commands_data  # 延迟导入
        return getattr(commands_data, "cmd_" + name.replace("-", "_"))  # 按命名规则取函数（如 cmd_check_manifest）
    from cli import commands_query  # 查询侧命令
    mapping = {"retrieve": "cmd_retrieve", "ask": "cmd_ask", "eval": "cmd_eval", "selfcheck": "cmd_selfcheck", "loadtest": "cmd_loadtest"}  # 名称映射
    return getattr(commands_query, mapping[name])  # 返回对应函数


def main(argv: list[str] | None = None) -> int:  # CLI 主函数
    args = build_parser().parse_args(argv)  # 解析参数
    func = _dispatch(args.command)  # 找对应实现
    return int(func(args) or 0)  # 调用并返回退出码


if __name__ == "__main__":  # 直接运行本文件
    raise SystemExit(main())  # 退出码透传
