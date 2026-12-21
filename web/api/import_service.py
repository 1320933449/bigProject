import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

import dotenv
import uvicorn
from fastapi import FastAPI, BackgroundTasks, UploadFile, File
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse

from config.minio_config import minio_config
from processor.import_processor.main_graph import KBImportWorkflow
from utils.minio_utils import get_minio_client
from utils.task_utils import add_running_task, add_done_task, update_task_status, get_done_task_list, \
    get_running_task_list, get_task_status

# 加载配置文件
dotenv.load_dotenv()

app = FastAPI(
    title="掌柜智库-导入api",
    description="导入系统的api接口服务"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/import.html")
async def get_import_page():
    parent_path = Path(__file__).absolute().parent.parent
    html_path = parent_path / "pages" / "import.html"
    return FileResponse(html_path)


@app.post("/upload", summary="", description="")
async def upload_file(bg_task: BackgroundTasks, files: List[UploadFile] = File(...)):
    print("上传文件到服务器本地...")
    task_ids = []
    data_based_root_dir = os.getenv("DATA_BASED_ROOT_DIR")  # 生成文件的服务器目录
    data_dir = os.path.join(data_based_root_dir, datetime.now().strftime("%Y%m%d"))
    print("存储文件的目录:", data_dir)

    for file in files:
        task_id = str(uuid.uuid4())  # 随机字符串
        task_ids.append(task_id)

        # 添加上传日志
        add_running_task(task_id, "upload_file")

        # 将file放入服务器到本地目录
        file_dir = os.path.join(data_dir, task_id)  # 将文件放在用任务id命名的目录下面
        os.makedirs(file_dir, exist_ok=True)
        import_file_path = os.path.join(file_dir, file.filename)
        with open(import_file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # minio将上传的文件在服务器上备份一份
        print("minio备份...")
        minio_client = get_minio_client()
        minio_bucket_name = minio_config.bucket_name  # os.getenv("MINIO_BUCKET_NAME")
        minio_object_name = f"pdf_files/{datetime.now().strftime('%Y%m%d')}/{file.filename}"
        minio_client.fput_object(
            bucket_name=minio_bucket_name,
            object_name=minio_object_name,
            file_path=import_file_path,
            content_type=file.content_type
        )

        # 记日志
        add_done_task(task_id, "upload_file")

        # 调用工作流
        bg_task.add_task(run_graph_task, task_id, file_dir, import_file_path)

    return {"code": 200, "message": "文件上传成功", "task_ids": task_ids}


# 导入工作流
def run_graph_task(task_id, file_dir, import_file_path):
    print("调用import工作流...")
    update_task_status(task_id, "processing")

    # 工作流
    import_work_flow = KBImportWorkflow()
    init_state = {
        "import_file_path": import_file_path,
        "file_dir": file_dir,
        "task_id": task_id,
    }
    for event in import_work_flow.run(init_state, stream=True):
        for node_name, node_result in event.items():
            add_done_task(task_id, node_name)  # 前端输出xx节点已经完成
    update_task_status(task_id, "completed")


@app.get("/status/{task_id}")
async def get_status(task_id: str):
    # task_status_info:Dict[str,Any] = {}
    task_status_info: Dict[str, Any] = {
        "code": 200,
        "task_id": task_id,
        "done_list": get_done_task_list(task_id),
        "running_list": get_running_task_list(task_id),
        "status": get_task_status(task_id)
    }
    return task_status_info


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
