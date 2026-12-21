import time
import zipfile
from pathlib import Path
import requests

from config.mineru_config import mineru_config
from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError, FileProcessingError
from processor.import_processor.state import ImportGraphState


class NodePDFToMD(BaseNode):
    """
    PDF 转 Markdown 节点：PDF结构化解析
    """

    name = "node_pdf_to_md"

    def process(self, state: ImportGraphState):
        print("node_pdf_to_md is running...")

        # 1 参数校验
        pdf_path_obj, output_dir_obj = self._step_1_validate_paths(state)  # 返回二元组

        # 2 上传和轮询url
        zip_url = self._step_2_upload_and_pull(pdf_path_obj)  # 返回下载url
        print("成功获得下载链接",zip_url)

        # 3下载和解压
        md_path = self._step_3_download_and_extract(zip_url, output_dir_obj, pdf_path_obj.stem)  # 返回解压文件所在位置
        print(f"解压完成,解压后文件名:{md_path}")

        # 4 读取md_content
        with open(md_path, "r", encoding="utf-8") as f:
            md_content = f.read()

        # # 5 更新state
        state["md_content"] = md_content  # 文档内容
        state["md_path"] = md_path  # 设置解压的md_path
        return state

    # 校验
    def _step_1_validate_paths(self, state):
        print("NodePDFToMD,_step_1_validate_paths is running...")
        pdf_path = state.get("pdf_path")
        if not pdf_path:
            raise StateFieldError(field_name="_step_1_validate_paths -> pdf_path没有...")
        file_dir = state.get("file_dir")
        if not file_dir:
            raise StateFieldError(field_name="_step_1_validate_paths -> file_dir没有...")

        pdf_path_obj = Path(pdf_path)
        file_dir_obj = Path(file_dir)

        if not pdf_path_obj.exists():
            raise StateFieldError(field_name="_step_1_validate_paths -> pdf路径不存在...")
        if not file_dir_obj.exists():
            raise StateFieldError(field_name="_step_1_validate_paths -> output_dir_obj路径不存在...")

        return pdf_path_obj, file_dir_obj

    # 上传和轮询url
    def _step_2_upload_and_pull(self, pdf_path_obj):

        # 网关和token
        api_token = mineru_config.api_token
        base_url = mineru_config.base_url

        # 申请上传链接
        header = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_token}"
        }

        data = {
            "files": [
                {"name": pdf_path_obj.name}
            ],
            "model_version": "vlm"
        }

        get_url = f"{base_url}/file-urls/batch"  # 请求接口

        # 发送http请求，请求上传链接
        get_response = requests.post(get_url, headers=header, json=data)
        if get_response.status_code != 200:
            print("上传链接获取失败", get_response.json())
            raise FileProcessingError(message="上传链接获取失败")
        get_result = get_response.json()
        if get_result["code"] != 0:
            print("上传链接获取失败", get_response.json())
            raise FileProcessingError(message="上传链接获取失败")
        batch_id = get_result["data"]["batch_id"]  # 批量任务id
        url = get_result["data"]["file_urls"][0]  # 上传的url
        # print("batch_id:", batch_id)
        # print("url:", url)

        # 上传文件
        with open(pdf_path_obj, "rb") as f:
            res_upload = requests.put(url, data=f)
            if res_upload.status_code != 200:
                raise FileProcessingError(message="上传失败")
            print("文档上传成功...")

        # 获取下载链接
        pull_url = f"{base_url}/extract-results/batch/{batch_id}"
        star_time = time.time()
        timeout_seconds = 300  # 最大超时时间
        pull_interval = 3  # 循环间隔
        while True:
            end_time = time.time() - star_time
            if end_time > timeout_seconds:
                raise FileProcessingError(message="获取任务结果超时...")
            try:
                res_pull = requests.get(url=pull_url, headers=header, timeout=10)
            except Exception as e:
                print("获取任务下载链接失败")
                time.sleep(pull_interval)  # mineru服务器任务未完成，等待一小会儿，继续请求
                continue
            if res_pull.status_code != 200:
                raise FileProcessingError(message="获取任务下载链接失败...")
            result = res_pull.json()
            if result["code"] != 0:
                raise FileProcessingError(message="服务器转换任务失败...")
            extract_results = result["data"]["extract_result"]
            extract_result = extract_results[0]
            state = extract_result["state"]
            if state == "done":
                full_zip_url = extract_result["full_zip_url"]
                return full_zip_url  # 完美结局：获得下载链接
            elif state == "failed":
                raise FileProcessingError(message="服务器解析失败...")
            else:
                # 其他情况：转换中，进行中，请等待
                time.sleep(pull_interval)  # mineru服务器任务未完成，等待一小会儿，继续请求

    # 下载和解压
    def _step_3_download_and_extract(self, zip_url, output_dir_obj, title):

        # 1 下载
        response = requests.get(zip_url)
        if response.status_code != 200:
            raise FileProcessingError(message="下载请求失败")
        zip_save_path = output_dir_obj / f"{title}_result.zip"
        with open(zip_save_path, "wb") as f:
            f.write(response.content)
        print(f"将zip压缩包放在{zip_save_path}目录下")

        # 2 创建解压目录
        extract_target_dir = output_dir_obj / title
        extract_target_dir.mkdir(parents=True, exist_ok=True)

        # 3 解压
        with zipfile.ZipFile(zip_save_path,"r") as f:
            f.extractall(extract_target_dir)
        print(f"已将{zip_save_path}压缩包解压到{extract_target_dir}目录下...")

        # 4 改名
        target_md_file = extract_target_dir / "full.md" # 老名字
        new_md_path = target_md_file.with_name(f"{title}.md") # 新名字
        target_md_file.replace(new_md_path) # 改名

        return str(new_md_path.absolute())


if __name__ == "__main__":
    init_state = {
        "pdf_path": "F:\\doc\\H3CLA2608室内无线网关用户手册-6W100-整本手册.pdf", "file_dir": r"F:\output"}

    node = NodePDFToMD()
    response = node.process(init_state)
    print(response)
