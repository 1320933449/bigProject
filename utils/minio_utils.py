"""MinIO 工具（懒加载）。

T0.4：MVP 关闭图片摘要，应用侧不直接依赖 MinIO（仅 Milvus 内部自带 MinIO）。
本模块保留给骨架的 c_node_md_img / import_service 使用：
- 不在模块导入时连接 MinIO（避免 import 触发网络 IO）；
- minio 包延迟导入（未安装 minio 时不影响模块导入）。
"""

import json

from config.minio_config import minio_config

_minio_client = None


def _build_minio_client():
    from minio import Minio

    client = Minio(
        endpoint=minio_config.endpoint,
        access_key=minio_config.access_key,
        secret_key=minio_config.secret_key,
        secure=False,
    )

    if not client.bucket_exists(minio_config.bucket_name):
        client.make_bucket(minio_config.bucket_name)

    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"AWS": ["*"]},
                "Action": ["s3:GetObject"],
                "Resource": [f"arn:aws:s3:::{minio_config.bucket_name}/*"],
            }
        ],
    }
    client.set_bucket_policy(minio_config.bucket_name, json.dumps(policy))
    return client


def get_minio_client():
    """首次调用时创建并缓存 MinIO 客户端；初始化失败返回 None（沿用骨架行为）。"""
    global _minio_client
    if _minio_client is not None:
        return _minio_client
    try:
        _minio_client = _build_minio_client()
    except Exception as e:  # pragma: no cover - 依赖外部服务
        print(e)
        _minio_client = None
    return _minio_client


if __name__ == "__main__":
    client = get_minio_client()
    print(client.bucket_exists("a123") if client else None)
