import logging
from pathlib import Path

import numpy as np
import torch

from .utils import (
    cropImageByBox,
    cv_imread,
    expand_box,
    get_xml_list,
    make_169square,
    opencv2pil,
    parse_xml,
    pil2imagetensor,
    read_index_and_folder,
    update_index_and_folder,
)

logger = logging.getLogger(__name__)


class AutoReadImgXml:
    # 常量定义
    DEFAULT_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")
    MASK_WHITE_VALUE = 255
    DEFAULT_ASPECT_RATIO = 1.778
    DEFAULT_INDEX_FILE_PATH = Path(__file__) / "image_index.txt"

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image_folder": (
                    "STRING",
                    {
                        "default": "X://path/to/images",
                        "vhs_path_extensions": [],
                        "type": "directory",
                        "description": "图片和XML文件所在文件夹",
                    },
                ),
                "index_file_path": (
                    "STRING",
                    {
                        "default": str(s.DEFAULT_INDEX_FILE_PATH),
                        "vhs_path_extensions": [".txt"],
                        "description": "索引文件路径（记录当前读取位置）",
                    },
                ),
                "API_FLAG": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "label_on": "yes",
                        "label_off": "no",
                        "description": "是否使用API模式（直接指定图片/XML路径）",
                    },
                ),
                "image_path": (
                    "STRING",
                    {
                        "default": "X://path/to/images/1.jpg",
                        "vhs_path_extensions": [],
                        "description": "单张图片路径（API模式）",
                    },
                ),
                "xml_path": (
                    "STRING",
                    {
                        "default": "X://path/to/images/1.xml",
                        "vhs_path_extensions": [".xml"],
                        "description": "单张XML路径（API模式）",
                    },
                ),
                "force_square": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "label_on": "yes",
                        "label_off": "no",
                        "description": "是否强制转换为16:9正方形框",
                    },
                ),
                "aspect_ratio": (
                    "FLOAT",
                    {
                        "default": s.DEFAULT_ASPECT_RATIO,
                        "min": 1,
                        "max": 2,
                        "step": 0.01,
                        "description": "宽高比（16:9=1.778）",
                    },
                ),
                "ith": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 999,
                        "step": 1,
                        "description": "选择第N个box（从0开始）",
                    },
                ),
                "padding": (
                    "FLOAT",
                    {
                        "default": 0.1,
                        "min": 0.0,
                        "max": 1.5,
                        "step": 0.1,
                        "description": "box扩展比例（0~1.5）",
                    },
                ),
                "seed": ("INT", {"default": -1, "description": "随机种子（暂未使用）"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "cut_img", "mask_img")
    FUNCTION = "process"
    CATEGORY = "my_node"

    def _load_image_and_xml(self, image_path: Path, xml_path: Path):
        """加载图片和XML并解析box，包含异常处理"""
        try:
            img = cv_imread(image_path)
            if img is None:
                raise ValueError(f"图片读取失败（路径：{image_path}）")
        except Exception as e:
            raise RuntimeError(f"加载图片出错：{str(e)}") from e

        try:
            boxes = parse_xml(xml_path)
            if not boxes:
                raise ValueError(f"XML文件无有效box（路径：{xml_path}）")
        except Exception as e:
            raise RuntimeError(f"解析XML出错：{str(e)}") from e

        return img, boxes

    def _process_box(
        self,
        box: tuple,
        img_width: int,
        img_height: int,
        force_square: bool,
        aspect_ratio: float,
        padding: float,
    ) -> tuple:
        """处理box：正方形转换 + 扩展"""
        if force_square:
            square_box = make_169square(box, img_width, img_height, aspect_ratio)
        else:
            square_box = box
        return expand_box(square_box, padding, img_width, img_height)

    def _get_image_path_from_xml(self, image_folder: Path, xml_path: Path) -> Path:
        """从XML路径推导图片路径（自动匹配后缀）"""
        xml_basename = xml_path.stem
        for ext in self.DEFAULT_IMAGE_EXTENSIONS:
            candidate_path = image_folder / f"{xml_basename}{ext}"
            if candidate_path.exists():
                return candidate_path
        raise FileNotFoundError(
            f"未找到{xml_basename}对应的图片文件（支持格式：{self.DEFAULT_IMAGE_EXTENSIONS}）"
        )

    def _mask_to_tensor(self, mask: np.ndarray):
        """单通道掩码转3通道Tensor（归一化）"""
        mask_3ch = np.repeat(mask[:, :, np.newaxis], 3, axis=-1)
        return torch.from_numpy(
            mask_3ch.astype(np.float32) / self.MASK_WHITE_VALUE
        ).unsqueeze(0)

    def process(
        self,
        image_folder: str,
        index_file_path: str,
        API_FLAG: bool,
        image_path: str,
        xml_path: str,
        padding: float,
        force_square: bool,
        aspect_ratio: float,
        ith: int,
    ):
        # 参数合法性校验
        if ith < 0:
            raise ValueError(f"ith参数不能为负数（当前值：{ith}）")
        if not (0.0 <= padding <= 1.5):
            raise ValueError(f"padding参数需在0.0~1.5之间（当前值：{padding}）")
        image_folder: Path = Path(image_folder)
        # 分支逻辑：API模式 / 索引模式
        if not API_FLAG:
            # 索引模式：校验文件夹 + 读取XML列表
            if not image_folder.is_dir():
                raise NotADirectoryError(f"图片文件夹不存在：{image_folder}")

            xmls = get_xml_list(image_folder)
            if not xmls:
                logger.warning("未在%s中找到XML文件", image_folder)
                empty_tensor = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
                return (empty_tensor, empty_tensor, empty_tensor)

            # 读取并校验索引
            image_folder_stored, index = read_index_and_folder(index_file_path)
            if image_folder != image_folder_stored or index >= len(xmls):
                index = 0

            # 推导图片/XML路径
            xml_path = image_folder / xmls[index]
            image_path = self._get_image_path_from_xml(image_folder, xml_path)
            logger.debug("索引模式 - 处理文件：%s", image_path)

            # 加载图片和XML
            img, boxes = self._load_image_and_xml(image_path, xml_path)

            # 更新索引
            update_index_and_folder(index_file_path, image_folder, index + 1)
        else:
            # API模式：直接加载指定文件
            img, boxes = self._load_image_and_xml(image_path, xml_path)
            logger.debug("API模式 - 处理文件：%s", image_path)

        # 处理box + 裁剪
        img_height, img_width = img.shape[:2]
        num = min(ith, len(boxes) - 1)
        box = boxes[num]
        expanded_box = self._process_box(
            box, img_width, img_height, force_square, aspect_ratio, padding
        )
        cropped_img = cropImageByBox(img, expanded_box)

        # 生成掩码, 大小等于背景，crop区域置白
        mask = np.zeros_like(img[:, :, 0])
        x1, y1, x2, y2 = expanded_box
        mask[y1:y2, x1:x2] = self.MASK_WHITE_VALUE

        # 转换为ComfyUI Tensor格式
        image_tensor = pil2imagetensor(opencv2pil(img))
        cropped_img_tensor = pil2imagetensor(opencv2pil(cropped_img))
        mask_tensor = self._mask_to_tensor(mask)

        return (image_tensor, cropped_img_tensor, mask_tensor)
