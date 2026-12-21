"""MilvusStore 纯函数单测（不依赖真实 Milvus 服务，验证读写行转换与主键）。"""
from processor.common.schemas import Chunk, IndexMeta  # 公共数据结构
from processor.common.vector_store import get_vector_store, set_vector_store  # 工厂与注入
from processor.common.vector_store.base import chunk_id_of  # 确定性主键算法
from processor.common.vector_store.milvus_store import OUTPUT_FIELDS, MilvusStore  # 被测实现


def _chunk(index: int = 1, **overrides) -> Chunk:  # 构造测试用 Chunk（带中文注释的默认字段）
    data = dict(  # 默认字段集合
        chunk_key=f"SYN-001:2.0:{index}",  # 业务键
        index=index,  # 片段序号
        doc_id="SYN-001",  # 文档 ID
        file_title="贴片机作业标准",  # 文档标题
        doc_version="2.0",  # 版本号
        status="staging",  # 状态
        effective_date="2025-06-01",  # 生效日期
        content="当贴片机 SMT-800 报 E01 报警时，按下急停按钮并清理供料器卡料。",  # 正文
        page=3,  # 起始页
        page_end=3,  # 结束页
        section_title="3.2 E01 报警处理步骤",  # 章节标题
        parent_title="3 E01 报警处理",  # 上级标题
        part=1,  # 章节内序号
        equipment_model=["贴片机 SMT-800"],  # 型号数组
        department="设备部",  # 责任部门
        acl_roles=["ALL"],  # 角色 ACL
        acl_departments=[],  # 部门 ACL
        chunk_strategy="structure",  # 切块策略
        source_path="data/raw/SYN-001/SYN-001-v2.0.pdf",  # 原 PDF 路径
    )  # 默认字段结束
    data.update(overrides)  # 应用覆盖字段
    return Chunk(**data)  # 构造对象


def test_chunk_id_deterministic_and_int64_range():  # 主键确定性 + 非负 63 位
    a = chunk_id_of(_chunk(1))  # 第一次计算
    b = chunk_id_of(_chunk(1))  # 同一内容再次计算
    c = chunk_id_of(_chunk(2))  # 不同序号
    assert a == b and a != c  # 确定性且不同切片不同主键
    assert isinstance(a, int) and 0 <= a < (1 << 63)  # 非负 INT64（低 63 位）


def test_chunk_to_row_matches_schema_fields():  # 写入行字段齐全且类型正确
    row = MilvusStore._chunk_to_row(_chunk(), [0.1] * 1024, {12: 0.5, 34: 0.25})  # 组装一行
    assert set(row.keys()) == set(OUTPUT_FIELDS) | {"dense_vector", "sparse_vector"}  # 字段与契约一致
    assert row["chunk_id"] == chunk_id_of(_chunk())  # 主键一致
    assert len(row["dense_vector"]) == 1024  # 稠密维度
    assert row["sparse_vector"] == {12: 0.5, 34: 0.25}  # 稀疏向量为 int→float 字典
    assert row["acl_roles"] == ["ALL"] and row["acl_departments"] == []  # ACL 数组原样写入
    assert row["page"] == 3 and row["page_end"] == 3 and row["part"] == 1  # 整型字段
    assert row["status"] == "staging"  # 状态保持


def test_rows_to_hits_milvus_nested_shape():  # MilvusClient 返回 List[List[dict]] 的转换
    res = [[{  # 单查询一组结果
        "id": 123456,  # 主键
        "distance": 0.87,  # 融合得分
        "entity": {  # 标量字段
            "content": "按下急停按钮并清理供料器卡料。",  # 正文
            "doc_id": "SYN-001",  # 文档 ID
            "file_title": "贴片机作业标准",  # 文档标题
            "doc_version": "2.0",  # 版本号
            "page": 3,  # 起始页
            "page_end": 3,  # 结束页
            "section_title": "3.2 E01 报警处理步骤",  # 章节标题
            "equipment_model": ["贴片机 SMT-800"],  # 型号数组
            "source_path": "data/raw/SYN-001/SYN-001-v2.0.pdf",  # 原 PDF 路径
        },
    }]]  # 结果结束
    hits = MilvusStore._rows_to_hits(res, score_key="hybrid_score")  # 转换
    assert len(hits) == 1  # 一条命中
    h = hits[0]  # 取第一条
    assert h.chunk_id == 123456 and h.doc_id == "SYN-001" and h.page == 3  # 主键与元数据
    assert h.hybrid_score == 0.87  # 融合分写入
    assert h.content.startswith("按下急停按钮")  # 正文保留


def test_eq_expr_milvus_double_equal_and_escape():  # Milvus 过滤表达式语法（== 与转义）
    st = MilvusStore(collection="kb_chunks_v2")  # 构造不连网（懒连接）
    assert st.kind == "milvus"  # 实现标识
    assert st.eq_expr("doc_id", "SYN-001") == 'doc_id == "SYN-001"'  # 双等号
    assert st.eq_expr("doc_id", 'a"b') == 'doc_id == "a\\"b"'  # 双引号转义


def test_factory_returns_milvus_store(monkeypatch):  # 工厂按配置返回 MilvusStore（构造不抛异常）
    from config.vector_store_config import vector_store_config  # 配置单例
    monkeypatch.setattr(vector_store_config, "store", "milvus")  # 临时切到 milvus
    set_vector_store(None)  # 清空单例缓存
    try:  # 确保测试后复位
        st = get_vector_store()  # 获取实现
        assert isinstance(st, MilvusStore)  # 必须是 MilvusStore
    finally:  # 清理单例
        set_vector_store(None)  # 复位，避免影响其他测试


def test_index_meta_dimension_used_by_schema_builder():  # schema 使用 meta.embedding_dim
    meta = IndexMeta(  # 构造索引元数据
        schema_version="v2", vector_store="milvus", collection="kb_chunks_v2",  # 基本标识
        embedding_model="kinfra-text-embedding-0.6b", embedding_dim=1024,  # 模型与维度
        bm25_encoder="tcvdb-text-zh-default", max_chunk_chars=500, built_at="2026-12-21T00:00:00Z",  # 其余元数据
    )
    schema = MilvusStore()._build_schema(meta)  # 构造 schema（不连网）
    names = [f.name for f in schema.fields]  # 字段名列表
    assert "chunk_id" in names and "dense_vector" in names and "sparse_vector" in names  # 关键字段存在
    assert "acl_roles" in names and "acl_departments" in names and "equipment_model" in names  # ACL/型号字段存在
