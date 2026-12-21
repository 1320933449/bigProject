import json
from pathlib import Path

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState
from utils.embedding_utils import generate_embeddings


class NodeBGEEmbedding(BaseNode):
    """
    混合向量化节点：使用 BGE-M3 模型将文本转换为向量
    """

    name = "node_bge_embedding"

    def process(self, state: ImportGraphState):
        print("node_bge_embedding is running...")

        # 1 参数检查
        chunks = self._step_1_validate_paths(state)

        # 2 生成向量
        output_data = self._step_2_generate_embeddings(chunks)
        # for item in output_data:
        #     print(item)
        #     print("------------------------------------------------")
        # 备份数据
        path = Path(state.get("md_path")).parent / f'{state.get("file_title")}_new_new_new_chunks.json'
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                output_data,
                f,
                ensure_ascii=False,
                indent=2,
            )

        # 3 更新state
        print("更新state...")
        state["chunks"] = output_data
        return state

    # 步骤1-参数
    def _step_1_validate_paths(self, state):
        print("向量化节点,_step_1_validate_paths ...")
        chunks = state.get("chunks")
        if not chunks:

            raise ValueError("参数错误:chunks")

        if not isinstance(chunks, list):
            raise StateFieldError(field_name="chunks",message="chunks类型错误")

        return chunks

    # 步骤2-向量化
    def _step_2_generate_embeddings(self, chunks):
        print("向量化节点,_step_2_generate_embeddings ...")
        # 批处理
        batch_size = 5
        output_data = [] # 转化完成后更新好的chunks
        for i in range(0,len(chunks),batch_size):
            five_texts = chunks[i:i+batch_size] # 元数据
            five_ready_texts = []
            for doc in five_texts:
                item_name = doc["item_name"]
                content = doc["content"]
                five_ready_texts.append(f"{item_name}\n{content}")
            embeddings = generate_embeddings(five_ready_texts) # 向量数据
            for j,doc in enumerate(five_texts):
                item = doc.copy()
                dense = embeddings["dense"][j] # 转化的向量的第j项
                sparse = embeddings["sparse"][j] # 转化的向量的第j项
                item["dense_vector"] = dense
                item["sparse_vector"] = sparse
                output_data.append(item)

        return output_data

if __name__ == "__main__":
    path = r"F:\output\H3CLA2608室内无线网关用户手册-6W100-整本手册\H3CLA2608室内无线网关用户手册-6W100-整本手册_new_new_chunks.json"
    with open(path, "r", encoding="utf-8") as f:
        chunks_content = f.read()
    json_data = json.loads(chunks_content)

    init_state = {
        "chunks":json_data,
        "file_title": "H3CLA2608室内无线网关用户手册-6W100-整本手册",
        "md_path": r"F:\output\H3CLA2608室内无线网关用户手册-6W100-整本手册\H3CLA2608室内无线网关用户手册-6W100-整本手册_new.md"
    }
    # node = NodeBGEEmbedding()
    # response = node(init_state)
    response = NodeBGEEmbedding().process(init_state)
    # print(response)