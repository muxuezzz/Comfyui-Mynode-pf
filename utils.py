import os
import xml.etree.ElementTree as ET
from enum import Enum
from pathlib import Path
from typing import Union

import cv2
import numpy as np
import torch
from PIL import Image

DEFAULT_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


# 读取图像，解决imread不能读取中文路径的问题
def cv_imread(file_path: str | Path):
    img_mat = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    return img_mat


def cv_save(file_path, newimg):
    cv2.imencode(".jpg", newimg)[1].tofile(file_path)  # 保存图片


def find_images(image_folder: Path):
    # 支持的图片格式
    image_extensions = DEFAULT_IMAGE_EXTENSIONS

    # 存储找到的图片路径
    images = []

    # 使用Path.rglob遍历文件夹及其子文件夹
    for img_path in image_folder.rglob("*"):
        if img_path.suffix.lower() in image_extensions:
            images.append(img_path)

    return images


def read_txt_file(txt_path: Path):
    with open(txt_path, "r") as file:
        content = file.read()
    return content


def imagetensor2opencv(image_tensor: torch.Tensor) -> np.ndarray:
    # 转换为NumPy数组
    image_np = image_tensor.numpy()
    if image_np.shape[0] == 3:  # 如果第一个维度是 3，那么需要调整形状
        image_np = image_np.transpose(1, 2, 0)  # 转换为 HWC 格式

    image_array = image_np.astype(np.uint8)
    return image_array


def opencv2imagetensor(array: np.ndarray) -> torch.Tensor:
    # 将数据类型转换为float32
    array = array.astype(np.float32)
    # OpenCV的形状是(H, W, C)，PyTorch的形状是(C, H, W)
    array = np.transpose(array, (2, 0, 1))
    # 将numpy数组转换为张量
    tensor = torch.from_numpy(array)
    return tensor


def imagetensor2pil(image: torch.Tensor) -> Image.Image:
    # 确保输入 Tensor 是四维，具有 (B, C, H, W) 结构
    if len(image.shape) == 4:
        # 将图像从 (1, H, W, C) 转换为 (H, W, C)
        image = image.squeeze(0)

    print(f"处理后的图像形状：{image.shape}")

    image_np = image.cpu().numpy()  # Change from CxHxW to HxWxC for Pillow

    if image_np.shape[0] == 3:  # 如果第一个维度是 3，那么需要调整形状
        image_np = image_np.transpose(1, 2, 0)  # 转换为 HWC 格式

    image_np = (image_np * 255).astype(
        np.uint8
    )  # Convert float [0,1] tensor to uint8 image

    image = Image.fromarray(image_np)
    return image


def pil2imagetensor(image: Image.Image) -> torch.Tensor:
    # 将 PIL 图像转换为 torch tensor
    tensor_image = torch.from_numpy(np.array(image)).float() / 255
    tensor_image = torch.unsqueeze(tensor_image, 0)
    print(
        f"tensor 图像形状: {tensor_image.shape}, 最大值: {tensor_image.max()}, 最小值: {tensor_image.min()}"
    )
    return tensor_image


def pil2opencv(pil_image: Image.Image) -> np.ndarray:
    image_cv = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    return image_cv


def opencv2pil(image_cv: np.ndarray) -> Image.Image:
    # 将 OpenCV 图像转换为 RGB 格式
    image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)

    # 将 numpy 数组转换为 PIL 图像
    pil_image = Image.fromarray(image_rgb)
    return pil_image


# 获取图片列表
def get_image_list(image_folder: Path) -> list[Path]:
    images = [
        f
        for f in image_folder.rglob("*")
        if f.is_file() and f.suffix.lower() in [".png", ".jpg", ".jpeg"]
    ]
    return images


def get_xml_list(image_folder: Path) -> list[Path]:
    xmls = [
        f for f in image_folder.rglob("*") if f.is_file() and f.suffix.lower() == ".xml"
    ]
    return xmls


# 读取索引
def read_index(index_file: Path) -> int:
    with open(index_file, "r") as f:
        index = int(f.read())
    return index


# 更新索引
def update_index(index_file: Path, index: int):
    with open(index_file, "w") as f:
        f.write(str(index))


# 读取索引和文件夹路径
def read_index_and_folder(index_file: Path):
    with open(index_file, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
        print(lines)
    image_folder_stored = lines[0].strip() if lines else ""
    index = int(lines[1].strip()) if len(lines) > 1 else 0
    return image_folder_stored, index


# 更新索引和文件夹路径
def update_index_and_folder(index_file: Path, image_folder: str | Path, index: int):
    with open(index_file, "w", encoding="utf-8") as f:
        f.write(f"{image_folder}\n{index}")


def parse_xml(xml_path: Path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    boxes = []
    for obj in root.findall("object"):
        bbox = obj.find("bndbox")
        x_min = int(bbox.find("xmin").text)
        y_min = int(bbox.find("ymin").text)
        x_max = int(bbox.find("xmax").text)
        y_max = int(bbox.find("ymax").text)
        boxes.append((x_min, y_min, x_max, y_max))
    return boxes


def get_xml_img_extension(xml_path: Path) -> str:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    # 获取 filename 元素的文本内容
    filename = root.find("filename").text

    # 使用 os.path.splitext 获取文件扩展名
    _, file_extension = os.path.splitext(filename)

    return file_extension


def expand_box(box: tuple, padding: float, img_width: int, img_height: int) -> tuple:
    if padding == 0:
        return box

    x_min, y_min, x_max, y_max = box
    w = x_max - x_min
    h = y_max - y_min
    x_pad = int(w * padding)
    y_pad = int(h * padding)

    x_min = max(0, x_min - x_pad)
    y_min = max(0, y_min - y_pad)
    x_max = min(img_width, x_max + x_pad)
    y_max = min(img_height, y_max + y_pad)

    return x_min, y_min, x_max, y_max


class AdjustMethod(Enum):
    """目标框调整方法枚举"""

    BY_HEIGHT = "height"  # 以高度为基准（原逻辑）
    BY_WIDTH = "width"  # 以宽度为基准
    BY_AREA = "area"  # 以面积为基准


def make_169square(
    box: tuple[int, int, int, int],
    img_width: int,
    img_height: int,
    aspect_ratio: float = 16 / 9,
    adjust_method: Union[AdjustMethod, str] = AdjustMethod.BY_HEIGHT,
) -> tuple[int, int, int, int]:
    """
    将目标框调整为指定宽高比（默认16:9），支持多种调整基准

    Args:
        box: 原始框坐标 (x_min, y_min, x_max, y_max)
        img_width: 图像宽度
        img_height: 图像高度
        aspect_ratio: 目标宽高比（默认16/9）
        adjust_method: 调整基准方法
            - BY_HEIGHT: 以原始高度为基准计算目标宽度（原逻辑）
            - BY_WIDTH: 以原始宽度为基准计算目标高度
            - BY_AREA: 保持原始面积不变，计算符合比例的宽高

    Returns:
        调整后的框坐标 (x_min, y_min, x_max, y_max)
    """
    # 统一调整方法参数格式
    if isinstance(adjust_method, str):
        adjust_method = AdjustMethod(adjust_method.lower())

    x1, y1, x2, y2 = box
    orig_w = x2 - x1  # 原始宽度
    orig_h = y2 - y1  # 原始高度
    orig_area = orig_w * orig_h  # 原始面积
    center_x = (x1 + x2) / 2  # 原始中心X
    center_y = (y1 + y2) / 2  # 原始中心Y

    # 根据调整方法计算目标宽高
    if adjust_method == AdjustMethod.BY_HEIGHT:
        # 以高度为基准：高度不变，计算目标宽度
        target_h = orig_h
        target_w = target_h * aspect_ratio
    elif adjust_method == AdjustMethod.BY_WIDTH:
        # 以宽度为基准：宽度不变，计算目标高度
        target_w = orig_w
        target_h = target_w / aspect_ratio
    elif adjust_method == AdjustMethod.BY_AREA:
        # 以面积为基准：保持面积不变，计算符合比例的宽高
        target_w = (orig_area * aspect_ratio) ** 0.5
        target_h = orig_area / target_w
    else:
        raise ValueError(
            f"不支持的调整方法：{adjust_method}，可选值：{[e.value for e in AdjustMethod]}"
        )

    # 基于目标宽高计算新坐标（居中）
    new_x1 = center_x - target_w / 2
    new_x2 = center_x + target_w / 2
    new_y1 = center_y - target_h / 2
    new_y2 = center_y + target_h / 2

    # 边界裁剪（保证不超出图像范围）
    new_x1_clipped = max(0.0, new_x1)
    new_x2_clipped = min(float(img_width), new_x2)
    new_y1_clipped = max(0.0, new_y1)
    new_y2_clipped = min(float(img_height), new_y2)

    # 宽度不足时补充边界（优先保证宽度，中心点仅在边界限制时偏移）
    if new_x2_clipped - new_x1_clipped < target_w:
        if new_x1_clipped == 0.0:
            new_x2_clipped = target_w
        elif new_x2_clipped == img_width:
            new_x1_clipped = img_width - target_w

    # 高度不足时补充边界（优先保证高度，中心点仅在边界限制时偏移）
    if new_y2_clipped - new_y1_clipped < target_h:
        if new_y1_clipped == 0.0:
            new_y2_clipped = target_h
        elif new_y2_clipped == img_height:
            new_y1_clipped = img_height - target_h

    # 转换为整数并返回
    return (
        int(round(new_x1_clipped)),
        int(round(new_y1_clipped)),
        int(round(new_x2_clipped)),
        int(round(new_y2_clipped)),
    )


def cropImageByBox(img: np.ndarray, box: tuple) -> np.ndarray:
    x_min, y_min, x_max, y_max = box
    cropped_img = img[y_min:y_max, x_min:x_max]
    return cropped_img
    # cv2.imwrite(os.path.join(output_folder, img_name), cropped_img)


def calculate_new_coordinates(A: tuple, B: tuple) -> tuple:
    """
    Calculate the new coordinates of A in the cropped image based on the coordinates of B.

    :param A: Tuple containing the coordinates of A (x, y, x1, y1)
    :param B: Tuple containing the coordinates of B (x_min, y_min, x_max, y_max)
    :return: Tuple containing the new coordinates of A in the cropped image
    """
    x, y, x1, y1 = A
    x_min, y_min, x_max, y_max = B

    # Calculating the new coordinates of A in the cropped_img
    new_x = x - x_min
    new_y = y - y_min
    new_x1 = x1 - x_min
    new_y1 = y1 - y_min

    return new_x, new_y, new_x1, new_y1


def make_square(box: tuple, img_width: int, img_height: int) -> tuple:
    x_min, y_min, x_max, y_max = box
    w = x_max - x_min
    h = y_max - y_min
    max_side = max(w, h)

    ratio = 1.777778

    if w > h:
        y_min = y_min - (w - h) // 2
        y_max = y_max + (w - h) // 2
    else:
        x_min = x_min - (h - w) // 2
        x_max = x_max + (h - w) // 2
    # 确保坐标值均大于等于0
    x_min = max(0, x_min)
    y_min = max(0, y_min)
    x_max = max(img_width, x_max)
    y_max = max(img_height, y_max)

    return x_min, y_min, x_max, y_max


class AdjustMethod(Enum):
    """目标框调整方法枚举"""

    BY_HEIGHT = "by_height"  # 以高度为基准（原逻辑）
    BY_WIDTH = "by_width"  # 以宽度为基准
    BY_AREA = "by_area"  # 以面积为基准


def crop_and_save(
    img: np.ndarray, box: tuple, output_folder: str = "", img_name: str = ""
) -> np.ndarray:
    x_min, y_min, x_max, y_max = box
    cropped_img = img[y_min:y_max, x_min:x_max]
    return cropped_img
    # cv2.imwrite(os.path.join(output_folder, img_name), cropped_img)
