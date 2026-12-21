import json
from pathlib import Path
from typing import List

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from pymilvus import DataType

from config.milvus_config import milvus_config
from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.prompt.item_name_recognition import ITEM_NAME_SYSTEM_PROMPT, \
    ITEM_NAME_USER_PROMPT_TEMPLATE
from processor.import_processor.state import ImportGraphState
from utils.embedding_utils import generate_embeddings
from utils.llm_utils import get_llm_client
from utils.milvus_utils import get_milvus_client, escape_milvus_string


class NodeItemNameRecognition(BaseNode):
    """
    主体识别节点：主体识别与标签提取
    """

    name = "node_item_name_recognition"

    def process(self, state: ImportGraphState):
        print("node_item_name_recognition is running...")

        # 1 参数校验
        file_title, chunks = self._step_1_get_inputs(state)

        # 2 构建上下文
        context = self._step_2_build_context(file_title, chunks)
        # print(context)

        # 3 模型识别(item_name)
        item_name = self._step_3_call_llm(file_title, context)
        print(item_name)

        # 4 回填数据(chunks)
        self._step_4_update_chunks(state, chunks, item_name)

        # 5 向量化(item_name)
        dense_vector, sparse_vector = self._step_5_generate_vectors(item_name)
        # print(dense_vector)
        # print(sparse_vector)

        # 6 存入milvus
        self._step_6_save_to_milvus(state, file_title, item_name, dense_vector, sparse_vector)

        return state

    # 步骤1-校验
    def _step_1_get_inputs(self, state):
        print("node_item_name_recognition,_step_1_get_inputs is running...")

        file_title = state.get("file_title")
        if not file_title:
            raise StateFieldError(field_name="file_title", message="file_title不能为空", expected_type=str)

        chunks = state.get("chunks")
        if not chunks:
            raise StateFieldError(field_name="chunks", message="chunks不能为空", expected_type=list)
        return file_title, chunks

    # 步骤2-构建上下文
    def _step_2_build_context(self, file_title, chunks):
        print("node_item_name_recognition,_step_2_build_context is running...")
        # 阈值
        k = self.config.item_name_chunk_k  # 片
        chunk_size = self.config.item_name_chunk_size  # 总长度

        parts: List[str] = []  # 包装处理过的chunk块
        total_chars = 0  # 记录总长度

        for index, chunk in enumerate(chunks[:k], start=1):
            chunk_title = chunk.get("title")
            chunk_content = chunk.get("content")

            piece = f"[切片{index}]\n标题:{chunk_title}\n内容:{chunk_content}"
            parts.append(piece)

            # 计算长度
            total_chars += len(piece)

            # 检查长度
            if total_chars > chunk_size:
                break

        # 截断处理
        context = "\n\n".join(parts).strip()
        final_context = context[:chunk_size]

        return final_context

    # 步骤3-调用大模型
    def _step_3_call_llm(self, file_title, context):
        print("node_item_name_recognition,_step_3_call_llm is running...")
        if not context:
            return file_title

        # llm
        # ChatOpenAI()
        ai = get_llm_client()

        # 拼接提示词
        prompt = f"""
        请从以下信息中识别出商品名称与型号：
        文件名：{file_title}
        
        正文切片（用于辅助识别）：
        {context}
        
        要求：
        1. 返回内容为字符串形式，最好是带品牌、型号和名称的完整商品名称。比如：苏伯尓5000W大功率电磁炉；
        2. 返回结果应该只包含商品名称，不要添加任何解释或其他内容；
        3. 如果无法识别商品名称,请返回空字符串。
        """
        messages = [
            SystemMessage(ITEM_NAME_SYSTEM_PROMPT),
            HumanMessage(content=prompt)
        ]

        # 调用
        response = ai.invoke(messages)
        item_name = getattr(response, "content", "").strip()
        item_name = item_name.replace(" ", "").replace("\n", "").replace("\t", "").replace("\r", "")

        if not item_name:
            item_name = file_title  # 兜底

        return item_name

    # 步骤4-数据回填
    def _step_4_update_chunks(self, state, chunks, item_name):
        print("node_item_name_recognition,_step_4_update_chunks is running...")
        state["item_name"] = item_name
        for chunk in chunks:
            chunk["item_name"] = item_name

        # title_new_chunks.json -> title_new_new_chunks.json
        #生成本地文件进行调试
        path = Path(state.get("md_path")).parent / f'{state.get("file_title")}_new_new_chunks.json'
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                chunks,
                f,
                ensure_ascii=False,
                indent=2,
            )
        state["chunks"] = chunks
        return state

    # 步骤5-向量转化
    def _step_5_generate_vectors(self, item_name):
        print("node_item_name_recognition,_step_5_generate_vectors is running...")
        embeddings = generate_embeddings([item_name])
        item_name_dense_vector = embeddings["dense"][0]
        item_name_sparse_vector = embeddings["sparse"][0]
        return item_name_dense_vector, item_name_sparse_vector

    # 步骤6
    def _step_6_save_to_milvus(self, state, file_title, item_name, dense_vector, sparse_vector):
        print("node_item_name_recognition,_step_6_save_to_milvus is running...")
        # 基本参数配置
        milvus_url = milvus_config.milvus_url
        collection_name = milvus_config.item_name_collection

        if not milvus_url or not collection_name:
            raise Exception("milvus_url and collection_name 配置信息读取失败")

        # milvus
        milvus_client = get_milvus_client()

        # 字段
        schema = milvus_client.create_schema(auto_id=True, enable_dynamic_field=True)
        schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=100)
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=100)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

        # 索引
        index_params = milvus_client.prepare_index_params()
        index_params.add_index(field_name="dense_vector",
                               index_name="dense_vector_index",
                               index_type="IVF_FLAT",  # 分组检索
                               metric_type="COSINE",  # 相似度函数
                               params={"nlist": 128}  # 分多少组
                               )  # 稠密向量索引
        index_params.add_index(field_name="sparse_vector",
                               index_name="sparse_vector_index",
                               index_type="SPARSE_INVERTED_INDEX",
                               metric_type="IP",
                               params={
                                   "inverted_index_algo": "DAAT_MAXSCORE",  # 索引工作方式：取最高分数
                                   "normalize": True,  # 归一化处理
                                   "quantization": "none"  # 关闭精度压缩
                               }
                               )  # 稀疏向量索引
        # 建表
        if not milvus_client.has_collection(collection_name):
            milvus_client.create_collection(collection_name=collection_name, schema=schema, index_params=index_params)

        # 幂等性删除
        # print("幂等性删除...")
        safe_item_name = escape_milvus_string(item_name)
        filter_expr = f'item_name=="{safe_item_name}"'
        milvus_client.delete(collection_name=collection_name,filter=filter_expr)

        # 插入数据
        print("插入数据...")
        data = {"file_title": file_title, "item_name": item_name,"dense_vector":dense_vector,"sparse_vector":sparse_vector}
        milvus_client.insert(collection_name,[data])
        milvus_client.load_collection(collection_name) # 将刚插入的数据加载到缓存中

        # 更新状态
        state["item_name"] = item_name
        return state


if __name__ == "__main__":
    path = Path(
        r"F:\output\H3CLA2608室内无线网关用户手册-6W100-整本手册\H3CLA2608室内无线网关用户手册-6W100-整本手册_new_chunks.json")
    with open(path, "r", encoding="utf-8") as f:
        chunks = f.read()
    init_state = {
        "file_title": "H3CLA2608室内无线网关用户手册-6W100-整本手册",
        "chunks": json.loads(chunks),
        "md_path": r"F:\output\H3CLA2608室内无线网关用户手册-6W100-整本手册\H3CLA2608室内无线网关用户手册-6W100-整本手册_new.md"
    }
    node = NodeItemNameRecognition()
    response = node(init_state)
    print(response)
