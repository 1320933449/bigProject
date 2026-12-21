"""冒烟测试：核心模块可导入、查询工作流可编译（不依赖任何外部服务）。"""

import importlib

import pytest

CORE_MODULES = [
    "config.app_config",
    "config.auth_config",
    "config.embedding_config",
    "config.vector_store_config",
    "config.parser_config",
    "config.reranker_config",
    "processor.common.constants",
    "processor.common.error_codes",
    "processor.common.schemas",
    "processor.common.vector_store.base",
    "processor.common.vector_store",
    "utils.llm_utils",
    "utils.embedding_utils",
    "utils.reranker_http_utils",
    "utils.tencent_cloud_utils",
    "utils.auth_utils",
    "utils.chat_store",
    "utils.pii_scan",
    "utils.sse_utils",
    "processor.import_processor.parsers.pymupdf_parser",
    "processor.import_processor.chunkers.base",
    "processor.import_processor.index_writer",
    "processor.import_processor.pipeline",
    "processor.query_processor.main_graph",
    "processor.query_processor.runner",
    "web.api.query_service",
    "cli.main",
]


@pytest.mark.parametrize("module_name", CORE_MODULES)
def test_module_imports_without_external_services(module_name):
    assert importlib.import_module(module_name) is not None


def test_query_workflow_compiles_with_expected_nodes():
    from processor.query_processor.main_graph import (
        KBQueryWorkflow, NODE_A, NODE_B, NODE_C, NODE_E, NODE_F, NODE_G, NODE_H, NODE_I,
    )

    workflow = KBQueryWorkflow()
    graph = workflow.graph  # 编译后的图（懒加载）
    assert graph is not None
    nodes = set(getattr(graph, "nodes", {}) or {})
    if nodes:  # 新版本 langgraph 暴露 nodes
        for name in (NODE_A, NODE_B, NODE_C, NODE_E, NODE_F, NODE_H, NODE_G, NODE_I):
            assert name in nodes
        assert "d_node_web_search_mcp" not in nodes
        assert "g_node_answer_output" in nodes
