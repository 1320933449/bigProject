"""查询工作流（query_processor/main_graph.py，KBQueryWorkflow，F8 / SPEC §6.2）。

目标图：
START → a（查询理解：多轮改写 + 可选型号过滤）
  ├─ model_status=="absent"（E5）──────────────→ i（兜底输出）→ END
  └─ 否则 [b（路 A 召回） ∥ c（路 B HyDE 召回）] → e（RRF 20）→ f（RunRerank top5）
        → h（证据判定）─ kept≥1（answer）→ g（引用式流式生成）→ END
                       └ kept=0（fallback）→ i（兜底输出）→ END
（鉴权在服务层中间件完成；节点异常向上抛出，由服务层转 SSE ERROR。）
"""
from __future__ import annotations  # 延迟类型解析

from typing import Any, Iterator  # 类型注解

from langgraph.graph import END, START, StateGraph  # LangGraph 图构建（START/END 入口出口）

from processor.query_processor.nodes.a_node_query_understand import NodeQueryUnderstand  # a：查询理解
from processor.query_processor.nodes.b_node_search_embedding import NodeSearchEmbedding  # b：路 A 混合检索
from processor.query_processor.nodes.c_node_search_embedding_hyde import NodeSearchEmbeddingHyde  # c：路 B HyDE
from processor.query_processor.nodes.e_node_rrf import NodeRrf  # e：RRF 融合
from processor.query_processor.nodes.f_node_rerank import NodeRerank  # f：RunRerank 重排
from processor.query_processor.nodes.g_node_answer_output import NodeAnswerOutput  # g：引用式生成
from processor.query_processor.nodes.h_node_evidence_gate import NodeEvidenceGate  # h：证据判定
from processor.query_processor.nodes.i_node_fallback_output import NodeFallbackOutput  # i：兜底输出
from processor.query_processor.state import QueryGraphState  # 状态定义

NODE_A = "a_node_query_understand"  # 节点名常量（与图注册一致）
NODE_B = "b_node_search_embedding"  # 节点名常量
NODE_C = "c_node_search_embedding_hyde"  # 节点名常量
NODE_E = "e_node_rrf"  # 节点名常量
NODE_F = "f_node_rerank"  # 节点名常量
NODE_H = "h_node_evidence_gate"  # 节点名常量
NODE_G = "g_node_answer_output"  # 节点名常量
NODE_I = "i_node_fallback_output"  # 节点名常量


class KBQueryWorkflow:  # 查询工作流入口
    def __init__(self) -> None:  # 构造：延迟编译图
        self._compiled: Any = None  # 编译后的图缓存

    def run(self, init_state: dict[str, Any], stream: bool = False) -> Any:  # 运行工作流（invoke 或 stream）
        graph = self.graph  # 取编译后的图
        if stream:  # 流式模式（节点级增量，CLI/调试用）
            return graph.stream(init_state)  # 返回迭代器
        return graph.invoke(init_state)  # 阻塞执行并返回最终状态

    @property
    def graph(self) -> Any:  # 编译后的图（懒加载）
        if self._compiled is None:  # 尚未编译
            self._compiled = self.build_graph()  # 构建并编译
        return self._compiled  # 返回图

    @staticmethod
    def _route_after_a(state: QueryGraphState) -> Any:  # a 之后的条件路由
        qu = state.get("qu")  # 查询理解结果
        if state.get("decision") == "fallback":  # E5 型号无文档 / E21 无权查看历史版本：直接兜底
            return NODE_I  # 直接进入兜底节点
        if qu is not None and getattr(qu, "model_status", "none") == "absent":  # 型号明确但库中无该型号文档（E5）
            return NODE_I  # 直接进入兜底节点
        return [NODE_B, NODE_C]  # 否则两路并行召回（返回列表触发并行扇出）

    @staticmethod
    def _route_after_h(state: QueryGraphState) -> str:  # h 之后的条件路由
        return NODE_G if state.get("decision") == "answer" else NODE_I  # 有候选 → 生成；否则兜底

    def build_graph(self) -> Any:  # 组装并编译 StateGraph
        builder = StateGraph(QueryGraphState)  # 创建图
        # ===== 注册节点 =====
        builder.add_node(NODE_A, NodeQueryUnderstand())  # a：查询理解
        builder.add_node(NODE_B, NodeSearchEmbedding())  # b：路 A 召回
        builder.add_node(NODE_C, NodeSearchEmbeddingHyde())  # c：路 B HyDE 召回
        builder.add_node(NODE_E, NodeRrf())  # e：RRF 融合
        builder.add_node(NODE_F, NodeRerank())  # f：重排
        builder.add_node(NODE_H, NodeEvidenceGate())  # h：证据判定
        builder.add_node(NODE_G, NodeAnswerOutput())  # g：生成 + 引用校验
        builder.add_node(NODE_I, NodeFallbackOutput())  # i：兜底输出
        # ===== 注册边 =====
        builder.add_edge(START, NODE_A)  # 入口 → a
        builder.add_conditional_edges(  # a →（E5 兜底 / 两路并行召回）
            NODE_A, self._route_after_a,  # 条件函数
            {NODE_B: NODE_B, NODE_C: NODE_C, NODE_I: NODE_I},  # 路由映射
        )
        builder.add_edge(NODE_B, NODE_E)  # 路 A → e（汇合等待两路）
        builder.add_edge(NODE_C, NODE_E)  # 路 B → e
        builder.add_edge(NODE_E, NODE_F)  # e → f
        builder.add_edge(NODE_F, NODE_H)  # f → h
        builder.add_conditional_edges(  # h →（生成 / 兜底）
            NODE_H, self._route_after_h,  # 条件函数
            {NODE_G: NODE_G, NODE_I: NODE_I},  # 路由映射
        )
        builder.add_edge(NODE_G, END)  # 生成结束
        builder.add_edge(NODE_I, END)  # 兜底结束
        return builder.compile()  # 编译返回


__all__ = ["KBQueryWorkflow", "NODE_A", "NODE_B", "NODE_C", "NODE_E", "NODE_F", "NODE_H", "NODE_G", "NODE_I"]  # 对外导出
