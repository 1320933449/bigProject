import json
from pathlib import Path

from pymilvus import DataType

from config.milvus_config import milvus_config
from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError, MilvusError
from processor.import_processor.state import ImportGraphState
from utils.milvus_utils import get_milvus_client, escape_milvus_string


class NodeImportMilvus(BaseNode):
    """
    导入向量库节点：数据持久化
    """

    name = "node_import_milvus"

    def process(self, state: ImportGraphState):
        print("node_import_milvus is running...")

        # 1 校验
        chunks_json_data, vector_dimension = self._step_1_check_inputs(state)
        # for chunk in chunks_json_data:
        #     print(chunk)
        # print("-------------------------------------")
        # print(vector_dimension)

        # 2 准备集合
        milvus_client = self._step_2_prepare_collection(vector_dimension)

        # 3 数据清理
        self._step_3_clean_old_data(milvus_client, chunks_json_data)

        # 4 插入数据库
        update_chunks = self._step_4_insert_data(milvus_client, chunks_json_data)

        # 5 更新状态State
        state["chunks"] = update_chunks
        print("更新数据状态...")
        path = Path(state.get("md_path")).parent / f'{state.get("file_title")}_new_new_new_new_chunks.json'
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                update_chunks,
                f,
                ensure_ascii=False,
                indent=2,
            )
        return state

    # 步骤1-参数校验
    def _step_1_check_inputs(self, state):
        print("入库节点,_step_1_check_inputs...")
        chunks_json_data = state.get("chunks")
        if not chunks_json_data:
            raise StateFieldError(field_name="chunks", message="chunks不能为空...")
        # 获取维度
        vector_dimension = len(chunks_json_data[0]["dense_vector"])

        return chunks_json_data, vector_dimension

    def _step_2_prepare_collection(self, vector_dimension):
        print("入库节点,_step_2_prepare_collection...")
        milvus_client = get_milvus_client()

        # 判断集合
        collection_name = milvus_config.chunks_collection
        if not milvus_client.has_collection(collection_name):
            self.create_chunks_collection(milvus_client, collection_name)

        return milvus_client

    def _step_3_clean_old_data(self, milvus_client, chunks_json_data):
        print("入库节点,_step_3_clean_old_data...")
        # 条件
        file_title = chunks_json_data[0]["file_title"]

        # 清理
        self.clear_chunks_by_file_title(milvus_client, file_title)

    # 步骤4-插入数据
    def _step_4_insert_data(self, milvus_client, chunks_json_data):
        print("入库节点,_step_4_insert_data...")
        data_to_insert = []
        for chunk in chunks_json_data:
            item = chunk.copy()
            if "part" not in item:
                item["part"] = 0
            data_to_insert.append(item)

        # 批量插入
        insert_result = milvus_client.insert(collection_name=milvus_config.chunks_collection, data=data_to_insert)
        insert_count = insert_result.get("insert_count")
        print(f"导入模块，milvus数据库一共插入{insert_count}条数据...")

        # 主键回写
        insert_ids = insert_result.get("ids")  # 回写的主键顺序和插入数据的顺序一致
        for index, item in enumerate(chunks_json_data):
            item["chunk_id"] = str(insert_ids[index])  # 将milvus的主键回写到chunk块中

        return chunks_json_data

    # 步骤2-方法1-创建集合
    def create_chunks_collection(self, milvus_client, collection_name):
        # 字段
        schema = milvus_client.create_schema(auto_id=True, enable_dynamic_field=True)
        schema.add_field(field_name="chunk_id", datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=100)
        schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=100)
        schema.add_field(field_name="part", datatype=DataType.INT8)
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=100)
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=100)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

        # 索引
        index_params = milvus_client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_vector_index",
            index_type="AUTOINDEX",  # hnsw,ivf_flat,flat
            metric_type="COSINE"
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_name="sparse_vector_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={
                "inverted_index_algo": "DAAT_MAXSCORE",  # 索引工作方式：取最高分数
                "normalize": True,  # 归一化处理
                "quantization": "none"  # 关闭精度压缩
            }
        )

        if not milvus_client.has_collection(collection_name):
            milvus_client.create_collection(collection_name=collection_name, schema=schema, index_params=index_params)
        return milvus_client

    # 步骤3-方法1-清理旧数据
    def clear_chunks_by_file_title(self, milvus_client, file_title):
        try:
            file_title = escape_milvus_string(file_title)
            milvus_client.delete(collection_name=milvus_config.chunks_collection, filter=f'file_title=="{file_title}"')
        except Exception as e:
            raise MilvusError(f"数据库清理失败：{e}")


if __name__ == "__main__":
    path = r"F:\output\H3CLA2608室内无线网关用户手册-6W100-整本手册\H3CLA2608室内无线网关用户手册-6W100-整本手册_new_new_new_chunks.json"
    with open(path, "r", encoding="utf-8") as f:
        chunks_content = f.read()
    json_data = json.loads(chunks_content)

    init_state = {
        "chunks": json_data,
        "file_title": "H3CLA2608室内无线网关用户手册-6W100-整本手册",
        "md_path": r"F:\output\H3CLA2608室内无线网关用户手册-6W100-整本手册\H3CLA2608室内无线网关用户手册-6W100-整本手册_new.md"
    }

    response = NodeImportMilvus().process(init_state)
    print(response.get("file_title"))
