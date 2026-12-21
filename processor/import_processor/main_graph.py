from langgraph.constants import END
from langgraph.graph import StateGraph

from processor.import_processor.nodes.a_node_entry import NodeEntry
from processor.import_processor.nodes.b_node_pdf_to_md import NodePDFToMD
from processor.import_processor.nodes.c_node_md_img import NodeMDImg
from processor.import_processor.nodes.d_node_document_split import NodeDocumentSplit
from processor.import_processor.nodes.e_node_item_name_recognition import NodeItemNameRecognition
from processor.import_processor.nodes.f_node_bge_embedding import NodeBGEEmbedding
from processor.import_processor.nodes.g_node_import_milvus import NodeImportMilvus
from processor.import_processor.state import ImportGraphState


# wf = KBImportWorkflow()
# wf.run()
class KBImportWorkflow:
    def __init__(self, config=None):
        self._compiled_graph = None

    # 运行图
    def run(self, state: ImportGraphState, stream: bool = False):
        print("KBImportWorkflow is running...")
        if stream:
            return self.graph.stream(state, stream_mode="updates")
        else:
            return self.graph.invoke(state)

    # 组装graph
    @property
    def graph(self):
        print("graph is creating...")
        if self._compiled_graph is None:
            self._compiled_graph = self.build_graph()
        return self._compiled_graph

    def build_graph(self):
        # 创建图
        graph_builder = StateGraph(ImportGraphState)

        # 设置图
        graph_builder.add_node("a_node_entry", NodeEntry())
        graph_builder.add_node("b_node_pdf_to_md", NodePDFToMD())
        graph_builder.add_node("c_node_md_img", NodeMDImg())
        graph_builder.add_node("d_node_document_split", NodeDocumentSplit())
        graph_builder.add_node("e_node_item_name_recognition", NodeItemNameRecognition())
        graph_builder.add_node("f_node_bge_embedding", NodeBGEEmbedding())
        graph_builder.add_node("g_node_import_milvus", NodeImportMilvus())

        # 设置边
        graph_builder.set_entry_point("a_node_entry")
        graph_builder.add_conditional_edges("a_node_entry",
                                            self.route_after_entry,
                                            {
                                                "b_node_pdf_to_md": "b_node_pdf_to_md",
                                                "c_node_md_img": "c_node_md_img",
                                                END: END
                                            })

        graph_builder.add_edge("b_node_pdf_to_md", "c_node_md_img")
        graph_builder.add_edge("c_node_md_img", "d_node_document_split")
        graph_builder.add_edge("d_node_document_split", "e_node_item_name_recognition")
        graph_builder.add_edge("e_node_item_name_recognition", "f_node_bge_embedding")
        graph_builder.add_edge("f_node_bge_embedding", "g_node_import_milvus")

        # 编译图
        graph = graph_builder.compile()

        return graph

    @staticmethod
    def route_after_entry(state: ImportGraphState):
        print("route_after_entry is running,判断式pdf还是md的路由...")
        if state.get("is_pdf_read_enabled"):
            return "b_node_pdf_to_md"
        elif state.get("is_md_read_enabled"):
            return "c_node_md_img"
        else:
            print("路由判断用户上传的文档既不是pdf又不是md，直接结束工作流...")
            return END


if __name__ == "__main__":
    # 工作流
    workflow = KBImportWorkflow()

    # 初始化参数
    init_state = {"import_file_path": "F:\\doc\\华为擎云B730 用户指南-(PUCZ,Windows11_03,zh-cn).pdf"}

    # 执行工作流
    final_state = workflow.run(init_state, stream=False)
    # print(final_state)
