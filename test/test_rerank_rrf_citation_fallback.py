"""RRF / RunRerank 截断 / 引用校验 / 兜底 的纯逻辑测试。"""
from processor.common.schemas import DocMeta, QueryUnderstanding, RefDoc, RetrievalHit
from processor.query_processor.citation import verify_citations
from processor.query_processor.fallback import NOTICE, build_fallback
from processor.query_processor.nodes.e_node_rrf import rrf_merge
from processor.query_processor.nodes.f_node_rerank import build_rerank_inputs
from processor.query_processor.nodes.h_node_evidence_gate import NodeEvidenceGate


def _hit(cid, doc_id="SYN-001", ver="2.0", page=1, page_end=1, content="内容", title="贴片机作业标准", section="E01 报警处理"):
    return RetrievalHit(chunk_id=cid, content=content, doc_id=doc_id, file_title=title, doc_version=ver,
                        page=page, page_end=page_end, section_title=section, equipment_model=[], source_path="x.pdf")


def test_rrf_merge_rank_from_1():
    a = [_hit(1), _hit(2)]
    b = [_hit(2), _hit(3)]
    merged = rrf_merge([(a, 1.0), (b, 1.0)], k=60, max_results=20)
    # 文档 2 在两路中都出现 → RRF 分最高
    assert [h.chunk_id for h in merged][0] == 2
    assert merged[0].rrf_score == max(h.rrf_score for h in merged)
    # 排名从 1 起算：第一路第 1 名得分 = 1/(60+1)
    first_a_only = rrf_merge([([_hit(9)], 1.0)], k=60, max_results=5)
    assert abs(first_a_only[0].rrf_score - 1 / 61) < 1e-6


def test_rerank_input_budget():
    query = "贴片机报 E01 报警怎么处理"
    pool = [_hit(i, content="很长的正文" * 200, section="章节") for i in range(20)]
    docs, used = build_rerank_inputs(query, pool, 2000)
    assert len(docs) == len(used) and len(docs) <= 20
    assert len(query) + sum(len(d) for d in docs) <= 2000
    # 候选池为空
    assert build_rerank_inputs(query, [], 2000) == ([], [])


def test_evidence_gate_rule():
    node = NodeEvidenceGate()
    assert node({"reranked_docs": []})["decision"] == "fallback"
    assert node({"reranked_docs": []})["gate_reason"] == "no_evidence"
    assert node({"reranked_docs": [_hit(1)]})["decision"] == "answer"
    assert node({"reranked_docs": [_hit(1)]})["gate_reason"] == "ok"


def _ref(no=1, doc_id="SYN-001", title="贴片机作业标准", ver="2.0", page=2, page_end=3, content="第一步：按下急停按钮。"):
    return RefDoc(ref_no=no, doc_id=doc_id, file_title=title, doc_version=ver, page=page, page_end=page_end,
                  section_title="E01 报警处理", content=content, source_path="x.pdf")


def test_verify_citations_valid_and_invalid():
    refs = [_ref()]
    answer = "先按下急停按钮 [贴片机作业标准 2.0 · 第2页]，再检查供料器 [贴片机作业标准 2.0 · 第2–3页]，错误引用 [不存在 1.0 · 第9页]。"
    out = verify_citations(answer, refs)
    assert out["removed_invalid"] == 1
    assert len(out["citations"]) == 2
    assert "不存在 1.0" not in out["final_answer"]
    assert out["citations"][0]["doc_id"] == "SYN-001" and out["citations"][0]["page"] == 2
    assert out["citations"][1]["page"] == 2 and out["citations"][1]["page_end"] == 3
    # 没有任何有效引用 → citations 为空（上层替换为兜底，E11）
    out2 = verify_citations("没有任何引用的一句话。", refs)
    assert out2["citations"] == []
    out3 = verify_citations("错版本 [贴片机作业标准 1.0 · 第2页]", refs)
    assert out3["citations"] == [] and out3["removed_invalid"] == 1


def test_fallback_directions_from_real_sources():
    meta = DocMeta(doc_id="SYN-001", title="贴片机作业标准", version="2.0", status="现行", effective_date="2025-06-01",
                   supersedes="1.0", equipment_model=["贴片机 SMT-800"], department="设备部", contact="设备部-张工（合成）",
                   category="sop", allowed_roles=["ALL"], allowed_departments=[], file_path="x.pdf", source="t")
    pool = [_hit(1), _hit(2, section="1.2 日常点检")]
    out = build_fallback("no_evidence", None, pool, {"SYN-001": meta}, question="贴片机 E01 报警怎么处理")
    assert out.notice == NOTICE and out.model_notice is None
    kinds = {d.kind for d in out.directions}
    assert "doc_section" in kinds and "contact" in kinds and "keyword" in kinds
    assert "设备部 · 设备部-张工（合成）" in out.stream_text
    assert "仅供参考，非结论" in out.stream_text and "以上仅为方向参考，非结论。" in out.stream_text
    # E5：型号无文档话术
    qu = QueryUnderstanding(rewritten_query="q", equipment_models=["XX-9999"], model_explicit=True,
                            model_status="absent", filter_models=[])
    out_e5 = build_fallback("model_no_docs", qu, [], {}, question="XX-9999 怎么校准")
    assert out_e5.model_notice and "XX-9999" in out_e5.model_notice
    # 空候选池 + 空问题：不编造任何方向
    out_empty = build_fallback("no_evidence", None, [], {}, question="")
    assert "暂无可提供的相关资料方向" in out_empty.stream_text
    # 越权兜底：问题里出现的受限文档标题不得回声到兜底文本（防止泄露检测命中）
    restricted = DocMeta(doc_id="SYN-003", title="薪酬管理制度", version="1.0", status="现行", effective_date="2025-01-01",
                         supersedes=None, equipment_model=[], department="人力资源部", contact="人力资源部-赵人事（合成）",
                         category="regulation", allowed_roles=["HR", "MANAGER"], allowed_departments=[], file_path="x.pdf", source="t")
    out_restricted = build_fallback("no_evidence", None, pool, {"SYN-001": meta, "SYN-003": restricted},
                                    question="薪酬管理制度里绩效工资怎么算")
    assert "薪酬管理制度" not in out_restricted.stream_text  # 受限标题不出现
    assert "人力资源部-赵人事（合成）" not in out_restricted.stream_text  # 受限联系人也不出现
