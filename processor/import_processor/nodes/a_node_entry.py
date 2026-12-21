from pathlib import Path

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState


class NodeEntry(BaseNode):
    """
    入口节点：任务分发
    """

    name = "node_entry"

    def process(self, state: ImportGraphState):
        print("node_entry is running...")
        import_file_path = state.get("import_file_path")

        if not import_file_path:
            raise StateFieldError(field_name="import_file_path参数不存在...")
        import_file_path_obj = Path(import_file_path)

        if not import_file_path_obj.exists():
            raise StateFieldError(field_name="文件不存在...")

        if import_file_path_obj.suffix == ".md":
            state["is_md_read_enabled"] = True
            state["md_path"] = import_file_path
        elif import_file_path_obj.suffix == ".pdf":
            state["is_pdf_read_enabled"] = True
            state["pdf_path"] = import_file_path

        state["file_title"] = import_file_path_obj.stem
        # state["file_dir"] = r"F:\output" # todo 目前写死位置
        return state

# 节点测试
if __name__ == "__main__":
    path = "F:\\doc\\hak180使用说明书.pdf"
    # path_obj = Path(path)
    # stem = path_obj.stem # 文档名
    # name = path_obj.name
    # print(name)
    # print(stem)

    # 当前节点参数
    init_state = {"import_file_path": path}

    node_entry = NodeEntry()
    response = node_entry(init_state)
    print(response)

