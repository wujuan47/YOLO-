"""用 YOLOv8 跑通本 COCO 格式 X 光目标检测数据集的最小示例。

首次运行会在本数据集目录下创建 yolo_ready：
  - images/train、images/val：指向原始图像的 Windows 目录联接，不复制大图；
  - labels/train、labels/val：由 COCO JSON 自动转换得到的 YOLO 标签；
  - coco_patient.yaml：Ultralytics 的数据集配置文件。

默认仅训练 1 个 epoch，用于确认“数据读取—训练—验证”整条流程无误。
"""

import argparse
import json
import os
import shutil
import stat
from pathlib import Path

from ultralytics import YOLO


# 自动在脚本的上级目录中寻找公共数据集。这样根目录下不同模型文件夹都能共用同一份数据。
CODE_ROOT = Path(__file__).resolve().parent
DATASET_NAME = "coco_patient_7_1_2"


def find_data_root() -> Path:
    """向上查找包含公共数据集目录的项目根目录，不依赖当前运行目录。"""
    for parent in (CODE_ROOT, *CODE_ROOT.parents):
        candidate = parent / DATASET_NAME
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"未找到公共数据集目录 {DATASET_NAME}。请确认它位于脚本某个上级目录中。"
    )


DATA_ROOT = find_data_root()
# 每个模型各自保存转换后的标签、配置和缓存，避免不同算法互相覆盖。
READY_ROOT = CODE_ROOT / "yolo_ready"


def create_image_links(split: str, source_images: Path) -> None:
    """为图像创建硬链接，使 Ultralytics 正确从 images/ 映射到 labels/。

    硬链接与原图共用同一份磁盘数据，不会复制数 GB 的 X 光图像。
    """
    image_dir = READY_ROOT / "images" / split
    # 旧版本脚本曾创建目录联接；移除的只是本脚本生成的联接，不影响原始图像。
    is_reparse_point = image_dir.exists() and bool(
        os.lstat(image_dir).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )
    if image_dir.is_symlink() or is_reparse_point:
        image_dir.rmdir()
    image_dir.mkdir(parents=True, exist_ok=True)
    for source in source_images.glob("*.*"):
        destination = image_dir / source.name
        if destination.exists():
            continue
        try:
            os.link(source, destination)
        except OSError:
            # 少数文件系统不支持硬链接时，才退回复制，保证程序仍然可运行。
            shutil.copy2(source, destination)


def coco_to_yolo(split: str) -> None:
    """把一个 COCO 标注文件转换为 YOLO 的 cls xc yc w h 格式。"""
    annotation_file = DATA_ROOT / "annotations" / f"instances_{split}2017.json"
    with annotation_file.open("r", encoding="utf-8") as file:
        coco = json.load(file)

    image_info = {image["id"]: image for image in coco["images"]}
    annotations_by_image: dict[int, list[dict]] = {}
    for annotation in coco["annotations"]:
        # 只有一个类别 trouble，YOLO 的类别编号从 0 开始。
        annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)

    label_dir = READY_ROOT / "labels" / split
    label_dir.mkdir(parents=True, exist_ok=True)
    for image_id, image in image_info.items():
        width, height = image["width"], image["height"]
        lines = []
        for annotation in annotations_by_image.get(image_id, []):
            x, y, box_width, box_height = annotation["bbox"]
            # COCO 为左上角 x/y + 宽/高；YOLO 为归一化后的中心点 + 宽/高。
            x_center = (x + box_width / 2) / width
            y_center = (y + box_height / 2) / height
            norm_width = box_width / width
            norm_height = box_height / height
            # 跳过异常框，避免训练时出现非法标签。
            if norm_width <= 0 or norm_height <= 0:
                continue
            lines.append(f"0 {x_center:.6f} {y_center:.6f} {norm_width:.6f} {norm_height:.6f}")

        label_path = label_dir / f"{Path(image['file_name']).stem}.txt"
        label_path.write_text("\n".join(lines), encoding="utf-8")


def prepare_dataset() -> Path:
    """生成 YOLO 标签、图像目录联接和数据集 YAML，并返回 YAML 路径。"""
    for split in ("train", "val"):
        source_images = DATA_ROOT / f"{split}2017"
        if not source_images.is_dir():
            raise FileNotFoundError(f"未找到图像目录：{source_images}")
        create_image_links(split, source_images)
        coco_to_yolo(split)

    yaml_path = READY_ROOT / "coco_patient.yaml"
    yaml_content = (
        f"path: {READY_ROOT.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "nc: 1\n"
        "names:\n"
        "  0: trouble\n"
    )
    yaml_path.write_text(yaml_content, encoding="utf-8")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="最小 YOLOv8 训练示例")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数；默认 1，用于先跑通流程")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像边长；默认 640")
    parser.add_argument("--batch", type=int, default=2, help="批大小；显存不足时改为 1")
    parser.add_argument("--prepare-only", action="store_true", help="只转换数据，不开始训练")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLOv8 权重；首次使用会自动下载")
    args = parser.parse_args()

    yaml_path = prepare_dataset()
    print(f"数据集已准备完成：{yaml_path}")
    if args.prepare_only:
        return

    # 使用 CUDA；若当前机器没有可用 GPU，则自动退回 CPU。
    import torch

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(args.model)
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=0,  # Windows 下从 0 开始最稳定。
        device=device,
        project=str(CODE_ROOT / "yolo_runs"),
        name="yolov8_minimal",
    )


if __name__ == "__main__":
    main()
