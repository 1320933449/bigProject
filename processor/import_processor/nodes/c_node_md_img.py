import base64
import logging
import os
import re
import time
from collections import deque
from pathlib import Path

from config.lm_config import lm_config
from config.minio_config import minio_config
from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState
from utils.llm_utils import get_llm_client
from utils.minio_utils import get_minio_client


class NodeMDImg(BaseNode):
    """
    MarkDown图片处理节点：多模态图片理解
    """

    name = "node_md_img"

    def process(self, state: ImportGraphState):
        print("node_md_img is running...")

        # 1 参数校验
        md_content, md_path_obj, images_dir = self._step_1_get_content(state)  # 返回三元组
        # print("md_content", md_content)
        # print("md_path_obj", md_path_obj)
        # print("images_dir", images_dir)

        # 2 图片扫描
        target_images = self._step_2_scan_images(md_content, images_dir)  # 返回待处理图片元组列表
        # for target_image in target_images:
        #     print("============================================================")
        #     print(target_image)

        # 3 视觉模型摘要
        summaries = self._step_3_generate_summaries(md_path_obj.stem, target_images)  # 返回图片摘要列表
        # print(summaries)

        # 4 上传和替换
        new_md_content = self._step_4_upload_and_replace(md_path_obj.stem, target_images, summaries,
                                                         md_content)  # 返回网络版md_content

        # 5 备份保存
        new_md_file_path = self._step_5_backup_new_md_file(state["md_path"], new_md_content)

        state["md_path"] = new_md_file_path
        state["md_content"] = new_md_content
        return state

    # 步骤1-参数校验
    def _step_1_get_content(self, state):
        print("图片理解节点-参数校验...")

        md_path = state.get("md_path")
        if not md_path:
            raise StateFieldError(field_name=md_path)
        md_path_obj = Path(md_path)

        md_content = state["md_content"]
        if not md_content:
            with open(md_path, "r", encoding="utf-8") as f:
                md_content = f.read()

        # 拼接图片路径
        images_dir = md_path_obj.parent / "images"

        return md_content, md_path_obj, images_dir

    # 步骤2-图片扫描
    def _step_2_scan_images(self, md_content, images_dir) -> list[tuple[str, str, tuple[str, str]]]:
        print("图片理解节点-图片扫描...")
        target_images = []

        for image_file in os.listdir(images_dir):
            file_ext = os.path.splitext(image_file)[1].lower()
            if file_ext not in self.config.image_extensions:
                print(f"图片{image_file}格式不符合标准...")
                continue

            # 图片路径
            img_path = images_dir / image_file

            # 上下文
            context = self._find_image_in_md(md_content, image_file)  # 调用方法找到该图片所在的md_content中的位置的上下文信息
            if not context:
                print(f"图片{image_file}在md文档中未找到上下文...")
                continue

            target_images.append((image_file, img_path, context))

        return target_images

    # 步骤3-视觉摘要
    def _step_3_generate_summaries(self, title, target_images):
        print("图片理解节点-视觉摘要...")
        summaries = {}  # 字典
        request_queue = deque()
        for image_file, image_path, context in target_images:
            # 滑动窗口限流
            self._apply_api_rate_limit(request_queue, max_requests=20)  # 窗口限流(每分钟只允许请求模型10次)

            # 视觉模型调用
            summaries[image_file] = self._summarize_image(image_path, root_folder=title, image_context=context)

        return summaries

    # 步骤4-上传和替换
    def _step_4_upload_and_replace(self, title, target_images, summaries, md_content):
        print("图片理解节点-上传和替换...")

        minio_client = get_minio_client()  # 获得minio的客户端
        minio_img_dir = minio_config.img_dir  # 存储图片的目录名
        upload_dir = fr"{minio_img_dir}/{title}"  # 存储图片的目录名:images/设备title

        # 1 清理同名目录的文件信息
        self.clean_minio_directory(minio_client, upload_dir)

        # 2 批量上传图片，拼接访问地址urls
        urls = self.upload_images_batch(minio_client, upload_dir, target_images)
        # print(urls)

        # 3 合并图片信息和摘要信息
        image_info = self.merge_summary_and_url(summaries, urls)
        # print(image_info)

        # 4 替换md文档中的图片信息
        md_content = self._process_md_file(md_content, image_info)
        # print(md_content)

        return md_content

    # 步骤5-备份
    def _step_5_backup_new_md_file(self, md_path, new_md_content):
        print("图片理解节点-备份...")
        new_md_path = f"{os.path.splitext(md_path)[0]}_new.md"
        with open(new_md_path, "w", encoding="utf-8") as f:
            f.write(new_md_content)
        return new_md_path

    # 步骤2-方法1-查找图片上下文
    def _find_image_in_md(self, md_content, image_file, context_len=100):
        partern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_file) + ".*?\)")
        match = partern.search(md_content)
        if not match:
            return None
        start, end = match.span()
        pre_text = md_content[max(0, start - context_len):start]
        post_text = md_content[end:min(len(md_content), end + context_len)]
        return pre_text, post_text

    # 步骤3-方法1-滑动窗口限流控制
    def _apply_api_rate_limit(self, request_times, max_requests, window_seconds: int = 60):
        print("滑动窗口限流控制...")
        # 当前时间
        current_time = time.time()

        # 1. 清理滑动窗口外的过期请求时间戳，保证队列仅存窗口内的请求
        while request_times and current_time - request_times[0] >= window_seconds:
            request_times.popleft()

        # 2. 窗口内请求数达上限，计算并阻塞等待剩余时间
        if len(request_times) >= max_requests:
            # 计算需要等待的时长（窗口总时长 - 最早请求已存在的时长）
            sleep_duration = window_seconds - (current_time - request_times[0])
            if sleep_duration > 0:
                logging.getLogger().info(
                    f"触发API速率限制，窗口{window_seconds}秒内最多{max_requests}次，需等待：{sleep_duration:.2f} 秒")
                time.sleep(sleep_duration)
                # 等待后更新当前时间，重新清理过期请求（避免等待期间有请求过期）
                current_time = time.time()
                while request_times and current_time - request_times[0] >= window_seconds:
                    request_times.popleft()

        # 3. 记录当前请求时间戳，加入滑动窗口队列
        request_times.append(current_time)
        logging.getLogger().info(f"API请求时间戳已记录，当前{window_seconds}秒窗口内请求数：{len(request_times)}")

    # 步骤3-方法2-调用视觉模型
    def _summarize_image(self, image_path, root_folder, image_context):
        print("调用视觉模型...")
        # 1 图片转base64编码
        with open(image_path, "rb") as image_file:
            image_base64_str = base64.b64encode(image_file.read()).decode("utf-8")

        # 2 调用视觉模型
        vl_model = get_llm_client(lm_config.vl_model)

        # 3 提示词
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"""这是"{root_folder}"文件中的一张图片，图片上文部分为"{image_context[0]}"，下文部分为"{image_context[1]}"，请用中文简要总结这张图片的内容，用于 Markdown 图片标题。"""
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64_str}"
                        }
                    }
                ]
            }
        ]

        response = vl_model.invoke(messages)

        return response.content.strip().replace("\n", "")

    # 步骤4-方法1-清理文档的图片目录
    def clean_minio_directory(self, minio_client, upload_dir):
        print("clean_minio_directory，清理上传文件目录...")
        from minio.deleteobjects import DeleteObject  # 延迟导入：MVP 停用图片摘要，避免模块导入依赖 minio

        object_to_delete = minio_client.list_objects(minio_config.bucket_name, prefix=upload_dir, recursive=True)
        delete_list = [DeleteObject(obj.object_name) for obj in object_to_delete]
        if delete_list:
            generator = minio_client.remove_objects(minio_config.bucket_name, delete_list)
            for error in generator:
                print(f"删除目标失败，失败原因：{error}")

    # 步骤4-方法2-批量上传图片并且返回urls(dict)
    def upload_images_batch(self,
                            minio_client,
                            upload_dir,
                            target_images: list[tuple[str, str, tuple[str, str]]]) -> dict[str, str]:
        urls = {}
        for img_file, img_path, _ in target_images:
            object_name = f"{upload_dir}/{img_file}"
            urls[img_file] = self.upload_to_minio(minio_client, img_path,
                                                  object_name)  # object_name=路径/文件名 是minio上用来识别对象的唯一资源路径

        return urls

    # 步骤4-方法3-上传文件返回url
    def upload_to_minio(self, minio_client, img_path, object_name):
        success = minio_client.fput_object(
            bucket_name=minio_config.bucket_name,
            file_path=img_path,  # 本地文件位置
            object_name=object_name,  # minio对象位置
            content_type=f"image/{os.path.splitext(img_path)[1][1:]}"
        )
        url = f"http://{minio_config.endpoint}/{minio_config.bucket_name}/{object_name}"
        return url

    # 步骤4-方法4-合并摘要和url
    def merge_summary_and_url(self, summaries, urls):
        image_info = {}

        # 合并summary,url
        for image_file, summary in summaries.items():
            if url := urls.get(image_file):
                image_info[image_file] = (summary, url)

        return image_info

    # 步骤4-方法5-替换摘要和url
    def _process_md_file(self, md_content, image_info):
        for image_file, (summary, url) in image_info.items():
            pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_file) + ".*?\)")
            md_content = pattern.sub(lambda m: f"![{summary}]({url})", md_content)
        return md_content


if __name__ == "__main__":
    md_path = "F:\output\H3CLA2608室内无线网关用户手册-6W100-整本手册\H3CLA2608室内无线网关用户手册-6W100-整本手册.md"
    with open(md_path, "r", encoding="utf-8") as f:
        md_content = f.read()
    init_state = {
        "md_content": md_content,
        "md_path": "F:\output\H3CLA2608室内无线网关用户手册-6W100-整本手册\H3CLA2608室内无线网关用户手册-6W100-整本手册.md",
    }

    node = NodeMDImg()
    response = node(init_state)
    print(response)
