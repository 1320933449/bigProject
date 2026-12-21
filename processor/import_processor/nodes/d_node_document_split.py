import json
import re
from pathlib import Path
from typing import List, Dict

from langchain_text_splitters import RecursiveCharacterTextSplitter

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.import_config import get_config
from processor.import_processor.state import ImportGraphState


class NodeDocumentSplit(BaseNode):
    """
    文档切分节点：智能文档切片
    """

    name = "node_document_split"

    def process(self, state: ImportGraphState):
        print("node_document_split is running...")

        # 1 参数校验
        md_content, file_title, md_path = self._step_1_get_inputs(state)

        # 2 标题初切
        sections, title_count, lines_count = self._step_2_split_by_title(md_content, file_title)
        # print("title_count:", title_count)
        # print("lines_count:", lines_count)
        # for section in sections:
        #     print(section)

        # 3 无标题兜底
        sections = self._step_3_handle_no_title(md_content, sections, title_count, file_title)

        # 4 长切短合
        chunks = self._step_4_refine_chunks(sections)
        # print("chunks",chunks)
        # for chunk in chunks:
        #     print(chunk)

        # 5 打印记录
        self._step_5_print_stats(lines_count, chunks)

        # 6 保存chunks文档块
        self._step_6_backup(state, chunks)

        state["chunks"] = chunks
        return state

    # 步骤1参数校验
    def _step_1_get_inputs(self, state):
        print("节点4，step_1_get_inputs is running...")
        # 1、非空校验
        file_title = state.get("file_title")
        if not file_title:
            raise StateFieldError(field_name="file_title", message="文件标题不能为空", expected_type=str)

        md_content = state.get("md_content")
        if not md_content:
            raise StateFieldError(field_name="md_content", message="文件内容不能为空", expected_type=str)

        # 2、基础标准化：统一换行符
        md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")

        # md_path
        md_path = state.get("md_path")
        if not md_path:
            raise StateFieldError(field_name="md_path", message="路径不能为空", expected_type=str)

        return md_content, file_title, md_path

    # 步骤2-标题初切
    def _step_2_split_by_title(self, md_content, file_title):
        print("节点4，_step_2_split_by_title is running...")
        sections: List[Dict[str, str]] = []
        lines = md_content.split("\n")  # md的所有行
        current_lines = []  # 章节的普通行内容
        current_title = ""  # 当前标题
        title_count = 0  # 有多少个标题
        in_code_block = False  # 是否是代码块

        title_pattern = r'\s*#{1,6}\s+.+'  # 标题

        # 封装当前章节section
        def _flush_section():
            if not current_lines:
                return
            sections.append(
                {
                    # 章节数据结构
                    "title": current_title,
                    "content": "\n".join(current_lines),
                    "parent_title": "",
                    "file_title": file_title,
                }
            )

        for line in lines:
            striped_line = line.strip()

            # 特殊处理代码块
            if striped_line.startswith("```") or striped_line.startswith("~~~"):
                in_code_block = not in_code_block
                current_lines.append(line)  # 普通行
                continue

            if (not in_code_block) and (re.match(title_pattern, line)):
                # 你是一个标题
                _flush_section()  # 将前面的内容存入章节sections
                # 进入下一章
                current_title = striped_line  # 标题
                current_lines = [current_title]
                title_count += 1
            else:
                current_lines.append(line)

        _flush_section()
        return sections, title_count, len(lines)

    # 步骤3-兜底
    def _step_3_handle_no_title(self, md_content, sections, title_count, file_title):
        print("节点4，_step_3_handle_no_title is running...")
        if title_count == 0:
            return [
                {
                    # 章节数据结构
                    "title": file_title,
                    "content": md_content,
                    "parent_title": "",
                    "file_title": file_title,
                }
            ]
        return sections

    # 步骤4-精细化处理长切短合
    def _step_4_refine_chunks(self, sections):
        print("节点4，_step_4_refine_chunks is running...")

        refined_split = []  # 长切结果

        # 长切循环
        for section in sections:
            refined_split.extend(self.split_long_section(section))  # 长切

        # 短合
        final_chunks = self.merge_short_sections(refined_split)  # 短合

        # 兜底
        for chunk in final_chunks:
            if not chunk.get("parent_title"):
                chunk["parent_title"] = chunk.get("title") or ""

        return final_chunks

    # 步骤5
    def _step_5_print_stats(self, lines_count, sections):
        print("节点4，_step_5_print_stats ， 节点日志， is running...")
        chunk_num = len(sections)
        # 输出核心统计信息：原始行数/最终Chunk数/首个Chunk预览
        self.logger.info("-" * 50 + " 文档切分统计信息 " + "-" * 50)
        self.logger.info(f"MD原始文本总行数：{lines_count}")
        self.logger.info(f"最终生成Chunk数量：{chunk_num}")

    # 步骤6
    def _step_6_backup(self, state, chunks):
        print("节点4，_step_6_backup ， 文本块chunks输出， is running...")

        # title_new.md -> title_new_chunks.json
        path = Path(state.get("md_path")).parent / f'{state.get("file_title")}_new_chunks.json'
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                chunks,
                f,
                ensure_ascii=False,
                indent=2,
            )

    # 步骤4-方法1-长切
    def split_long_section(self, section):
        print("文档切分，长切...")
        # 对章节进行切分
        content = section["content"]

        # 判断长度
        content_len = len(content)

        # 符合标准
        if content_len <= get_config().max_content_length:
            return [section]

        title = section.get("title")
        prefix = f"{title}\n\n" if title else ""

        available_len = get_config().max_content_length - len(prefix)

        body = content  # 砍头
        if title and body.strip().lstrip().startswith(title):
            body = body[body.find(title) + len(title):].lstrip()

        # 切分器
        spliter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " "],
            chunk_overlap=10,
            chunk_size=available_len,
        )

        # 结果
        sub_sections: List[Dict[str, str]] = []

        # 切分
        for index, chunk in enumerate(spliter.split_text(body), start=1):
            text = chunk.strip()
            if not text:
                continue

            full_text = (prefix + text).strip()
            sub_sections.append({
                "title": f"{title} - {index}" if title else f"chunk - {index}",
                "content": full_text,
                "parent_title": title,
                "file_title": section["file_title"],
                "part": index
            })

        return sub_sections

    # 步骤4-方法2-短合
    def merge_short_sections(self, chunks):
        print("文档切分，短合...")

        # 返回结果
        merged_chunks = []
        # 当前块
        current_chunk = None

        if not chunks:
            return []

        for chunk in chunks:
            # 第一次循环给current_chunk赋值
            if current_chunk is None:
                current_chunk = chunk
                continue

            # 第1+n次循环
            is_current_short = len(current_chunk["content"]) < self.config.min_content_length  # 是否是小块
            is_same_parent = current_chunk.get("parent_title") == chunk.get("parent_title")  # 是否是同父标题

            if is_current_short and is_same_parent:  # 符合合并规则
                # 合并
                parent_title = chunk.get("parent_title")
                next_content = chunk["content"]
                if parent_title and next_content.startswith(parent_title):
                    next_content = next_content[len(parent_title):].lstrip()  # 去掉下一个块的头
                current_chunk["content"] = current_chunk["content"] + "\n\n" + next_content  # 合并
                if "part" in chunk:
                    current_chunk["part"] = chunk["part"]  # 等于大值，将来可以追溯合并历史
            else:
                merged_chunks.append(current_chunk)
                current_chunk = chunk

        # 最后一块
        if current_chunk is not None:
            merged_chunks.append(current_chunk)

        return merged_chunks


if __name__ == "__main__":
    node = NodeDocumentSplit()
    md_path = "F:\output\H3CLA2608室内无线网关用户手册-6W100-整本手册\H3CLA2608室内无线网关用户手册-6W100-整本手册_new.md"
    with open(md_path, "r", encoding="utf-8") as f:
        md_content = f.read()
    init_state = {
        "md_content": md_content,
        "file_title": "H3CLA2608室内无线网关用户手册-6W100-整本手册",
        "md_path": "F:\output\H3CLA2608室内无线网关用户手册-6W100-整本手册\H3CLA2608室内无线网关用户手册-6W100-整本手册_new.md"
    }
    response = node(init_state)
    print(response)
