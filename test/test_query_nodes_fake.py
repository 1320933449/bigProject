"""查询节点级假实现测试（fake LLM / fake 向量库，不访问任何网络）。"""
from dataclasses import asdict

from processor.common.constants import SSE_DELTA, STATUS_ANSWERED, STATUS_FALLBACK
from processor.common.schemas import QueryUnderstanding, RetrievalHit, UserContext
from processor.query_processor.main_graph import KBQueryWorkflow, NODE_B, NODE_C, NODE_I
from processor.query_processor.nodes import b_node_search_embedding as b_mod
from processor.query_processor.nodes import g_node_answer_output as g_mod
from processor.query_processor.nodes import a_node_query_understand as a_mod
from processor.query_processor.nodes.g_node_answer_output import NodeAnswerOutput
from processor.query_processor.nodes.i_node_fallback_output import NodeFallbackOutput


def _hit(cid=1, doc_id="SYN-001", ver="2.0", page=2, page_end=2, title="贴片机作业标准", section="E01 报警处理",
         content="第一步：按下急停按钮，确认设备停止运行。"):
    return RetrievalHit(chunk_id=cid, content=content, doc_id=doc_id, file_title=title, doc_version=ver,
                        page=page, page_end=page_end, section_title=section, equipment_model=[], source_path="x.pdf")


def _qu(model_status="none", filter_models=None, rewritten="贴片机报 E01 报警怎么处理"):
    return QueryUnderstanding(rewritten_query=rewritten, equipment_models=[], model_explicit=False,
                              model_status=model_status, filter_models=filter_models or [])


class _FakeStore:
    kind = "tencent_vectordb"

    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def hybrid_search(self, dense, sparse, filter_expr, **kw):
        self.calls.append(("hybrid", filter_expr, kw))
        return list(self.hits)

    def dense_search(self, dense, filter_expr, **kw):
        self.calls.append(("dense", filter_expr, kw))
        return list(self.hits)


def test_b_node_builds_acl_filter_and_searches(monkeypatch):
    store = _FakeStore([_hit(1), _hit(2)])
    monkeypatch.setattr(b_mod, "embed_query", lambda text: {"dense": [[0.1] * 1024], "sparse": [{1: 0.5}]})
    monkeypatch.setattr(b_mod, "get_vector_store", lambda: store)
    user = UserContext(user_id="u_eng", name="张工", department="设备部", roles=["ENGINEER"])
    out = b_mod.NodeSearchEmbedding()({"qu": _qu(filter_models=["贴片机 SMT-800"]), "user": user, "question": "q"})
    assert len(out["route_a_hits"]) == 2 and out["degraded_flags"] == []
    kind, expr, kw = store.calls[0]
    assert kind == "hybrid"
    assert 'status = "active"' in expr and "ENGINEER" in expr and "设备部" in expr and "贴片机 SMT-800" in expr
    assert kw["top_k_dense"] == 20 and kw["top_k_sparse"] == 20


def test_a_node_absent_model_routes_to_fallback(monkeypatch):
    monkeypatch.setattr(a_mod, "understand_query", lambda q, history=None: _qu(model_status="absent"))
    out = a_mod.NodeQueryUnderstand()({"question": "XX-9999 怎么校准", "history": []})
    assert out["decision"] == "fallback" and out["gate_reason"] == "model_no_docs"
    assert KBQueryWorkflow._route_after_a({"qu": out["qu"]}) == NODE_I
    assert KBQueryWorkflow._route_after_a({"qu": _qu()}) == [NODE_B, NODE_C]
    assert KBQueryWorkflow._route_after_h({"decision": "answer"}) == "g_node_answer_output"
    assert KBQueryWorkflow._route_after_h({"decision": "fallback"}) == NODE_I


class _Chunk:
    def __init__(self, content):
        self.content = content


class _FakeLLM:
    def __init__(self, pieces):
        self.pieces = pieces

    def stream(self, messages):
        for p in self.pieces:
            yield _Chunk(p)


def test_g_node_streams_and_verifies_citations(monkeypatch):
    events = []
    monkeypatch.setattr(g_mod, "get_llm_client", lambda **kw: _FakeLLM(["第一步按下急停按钮 ", "[贴片机作业标准 2.0 · 第2页]"]))
    state = {"reranked_docs": [_hit()], "qu": _qu(), "history": [], "question": "贴片机报 E01 报警怎么处理",
             "rrf_pool": [_hit()], "emit": lambda e, d: events.append((e, d)), "run_id": "r1"}
    out = NodeAnswerOutput()(state)
    assert out["generation_status"] == STATUS_ANSWERED
    assert len(out["citations"]) == 1 and out["citations"][0]["doc_id"] == "SYN-001"
    assert [e for e, _ in events if e == SSE_DELTA]
    assert "第一步按下急停按钮" in out["answer"]


def test_g_node_without_valid_citation_replaced_by_fallback(monkeypatch):
    events = []
    monkeypatch.setattr(g_mod, "get_llm_client", lambda **kw: _FakeLLM(["没有任何引用的回答。"]))
    state = {"reranked_docs": [_hit()], "qu": _qu(), "history": [], "question": "贴片机报 E01 报警怎么处理",
             "rrf_pool": [_hit()], "emit": lambda e, d: events.append((e, d)), "run_id": "r1"}
    out = NodeAnswerOutput()(state)
    assert out["generation_status"] == STATUS_FALLBACK and out["citations"] == []
    assert "未在现行文件中找到确切依据" in out["answer"]  # E11：整段替换为兜底（FINAL 为权威）


def test_g_node_notice_in_text_replaced_by_fallback(monkeypatch):  # 模型自述“未找到确切依据”时即使带引用也按兜底处理
    events = []
    monkeypatch.setattr(g_mod, "get_llm_client", lambda **kw: _FakeLLM(["未在现行文件中找到确切依据。参考资料没有相关步骤。[贴片机作业标准 2.0 · 第2页]"]))
    state = {"reranked_docs": [_hit()], "qu": _qu(), "history": [], "question": "贴片机每周保养什么",
             "rrf_pool": [_hit()], "emit": lambda e, d: events.append((e, d)), "run_id": "r1"}
    out = NodeAnswerOutput()(state)
    assert out["generation_status"] == STATUS_FALLBACK and out["citations"] == []  # 不作为已回答
    assert "未在现行文件中找到确切依据" in out["answer"]


def test_i_node_fallback_streams_and_sets_status():
    events = []
    state = {"gate_reason": "no_evidence", "qu": _qu(), "rrf_pool": [_hit()], "question": "贴片机报 E01 报警怎么处理",
             "emit": lambda e, d: events.append((e, d)), "run_id": "r1"}
    out = NodeFallbackOutput()(state)
    assert out["generation_status"] == STATUS_FALLBACK and out["citations"] == []
    assert "未在现行文件中找到确切依据" in out["answer"]
    assert events and events[0][0] == SSE_DELTA


def test_parallel_b_c_nodes_merge_flags_and_timings(monkeypatch):  # 并行分支同时写 degraded_flags/timings 不应报错
    from processor.query_processor.nodes.b_node_search_embedding import NodeSearchEmbedding  # b 节点类
    from processor.query_processor.nodes.c_node_search_embedding_hyde import NodeSearchEmbeddingHyde  # c 节点类
    from processor.query_processor.runner import build_initial_state  # 初始状态构造
    monkeypatch.setattr(a_mod, "understand_query", lambda q, history=None: _qu())  # 跳过真实 LLM 改写
    monkeypatch.setattr(NodeSearchEmbedding, "process", lambda self, s: {"route_a_hits": [], "degraded_flags": []})  # 路 A 无命中
    monkeypatch.setattr(NodeSearchEmbeddingHyde, "process", lambda self, s: {"route_b_hits": [], "degraded_flags": ["HYDE_DEGRADED"]})  # 路 B 降级
    user = UserContext(user_id="u_eng", name="张工", department="设备部", roles=["ENGINEER"])  # 测试用户
    events = []  # 事件收集
    init = build_initial_state(user, "贴片机报 E01 报警怎么处理", emit=lambda e, d: events.append((e, d)))  # 初始状态
    final = KBQueryWorkflow().run(init)  # 跑完整图（a → [b ∥ c] → e → f → h → i）
    assert "HYDE_DEGRADED" in (final.get("degraded_flags") or [])  # 降级标记合并成功
    assert "b_node_search_embedding" in (final.get("timings") or {})  # 路 A 耗时保留
    assert "c_node_search_embedding_hyde" in (final.get("timings") or {})  # 路 B 耗时保留
    assert final.get("generation_status") == STATUS_FALLBACK  # 无候选 → 兜底
