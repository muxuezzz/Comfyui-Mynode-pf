import logging
import os
import random
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


## 读取图像，解决imread不能读取中文路径的问题
def cv_imread(file_path=""):
    img_mat = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    return img_mat


def cv_save(file_path, newimg):
    cv2.imencode(".jpg", newimg)[1].tofile(file_path)  # 保存图片


def find_images(image_folder):
    # 支持的图片格式
    image_extensions = (".png", ".jpg")

    # 存储找到的图片路径
    images = []

    # 使用os.walk遍历文件夹及其子文件夹
    for root, dirs, files in os.walk(image_folder):
        for file in files:
            if file.lower().endswith(image_extensions):
                images.append(os.path.join(root, file))

    return images


def read_txt_file(txt_path):
    with open(txt_path, "r") as file:
        content = file.read()
    return content


def imagetensor2opencv(image_tensor):
    # 转换为NumPy数组
    image_np = image_tensor.numpy()
    if image_np.shape[0] == 3:  # 如果第一个维度是 3，那么需要调整形状
        image_np = image_np.transpose(1, 2, 0)  # 转换为 HWC 格式

    image_array = image_np.astype(np.uint8)
    return image_array


def opencv2imagetensor(array):
    # 将数据类型转换为float32
    array = array.astype(np.float32)
    # OpenCV的形状是(H, W, C)，PyTorch的形状是(C, H, W)
    array = np.transpose(array, (2, 0, 1))
    # 将numpy数组转换为张量
    tensor = torch.from_numpy(array)
    return tensor


def imagetensor2pil(image):
    # 确保输入 Tensor 是四维，具有 (B, C, H, W) 结构
    if len(image.shape) == 4:
        # 将图像从 (1, H, W, C) 转换为 (H, W, C)
        image = image.squeeze(0)

    print(f"处理后的图像形状：{image.shape}")

    image_np = image.cpu().numpy()  # Change from CxHxW to HxWxC for Pillow
    print(image_np.shape)  # 应该是 (2160, 3840, 3)
    print(image_np.dtype)  # 应该是 float32 或类似浮点类型

    if image_np.shape[0] == 3:  # 如果第一个维度是 3，那么需要调整形状
        image_np = image_np.transpose(1, 2, 0)  # 转换为 HWC 格式

    image_np = (image_np * 255).astype(
        np.uint8
    )  # Convert float [0,1] tensor to uint8 image

    image = Image.fromarray(image_np)
    return image


def pil2imagetensor(image):
    # 将 PIL 图像转换为 torch tensor
    tensor_image = torch.from_numpy(np.array(image)).float() / 255
    tensor_image = torch.unsqueeze(tensor_image, 0)
    print(
        f"tensor 图像形状: {tensor_image.shape}, 最大值: {tensor_image.max()}, 最小值: {tensor_image.min()}"
    )
    return tensor_image


def pil2opencv(pil_image):
    image_cv = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    return image_cv


def opencv2pil(image_cv):
    # 将 OpenCV 图像转换为 RGB 格式
    image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)

    # 将 numpy 数组转换为 PIL 图像
    pil_image = Image.fromarray(image_rgb)
    return pil_image


# 获取图片列表
def get_image_list(image_folder):
    images = [
        f
        for f in os.listdir(image_folder)
        if os.path.isfile(os.path.join(image_folder, f))
    ]
    return images


def get_xml_list(image_folder):
    xmls = [
        f
        for f in os.listdir(image_folder)
        if f.endswith(".xml") and os.path.isfile(os.path.join(image_folder, f))
    ]
    return xmls


# 读取索引
def read_index(index_file):
    with open(index_file, "r") as f:
        index = int(f.read())
    return index


# 更新索引
def update_index(index_file, index):
    with open(index_file, "w") as f:
        f.write(str(index))


# 读取索引和文件夹路径
def read_index_and_folder(index_file):
    with open(index_file, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
        print(lines)
    image_folder_stored = lines[0].strip() if lines else ""
    index = int(lines[1].strip()) if len(lines) > 1 else 0
    return image_folder_stored, index


# 更新索引和文件夹路径
def update_index_and_folder(index_file, image_folder, index):
    with open(index_file, "w", encoding="utf-8") as f:
        f.write(f"{image_folder}\n{index}")


class Mask_cut:
    """
    A example node

    Class methods
    -------------
    INPUT_TYPES (dict):
        Tell the main program input parameters of nodes.
    IS_CHANGED:
        optional method to control when the node is re executed.

    Attributes
    ----------
    RETURN_TYPES (`tuple`):
        The type of each element in the output tulple.
    RETURN_NAMES (`tuple`):
        Optional: The name of each output in the output tulple.
    FUNCTION (`str`):
        The name of the entry-point method. For example, if `FUNCTION = "execute"` then it will run Example().execute()
    OUTPUT_NODE ([`bool`]):
        If this node is an output node that outputs a result/image from the graph. The SaveImage node is an example.
        The backend iterates on these output nodes and tries to execute all their parents if their parent graph is properly connected.
        Assumed to be False if not present.
    CATEGORY (`str`):
        The category the node should appear in the UI.
    execute(s) -> tuple || None:
        The entry point method. The name of this method must be the same as the value of property `FUNCTION`.
        For example, if `FUNCTION = "execute"` then this method's name must be `execute`, if `FUNCTION = "foo"` then it must be `foo`.
    """

    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        """
        Return a dictionary which contains config for all input fields.
        Some types (string): "MODEL", "VAE", "CLIP", "CONDITIONING", "LATENT", "IMAGE", "INT", "STRING", "FLOAT".
        Input types "INT", "STRING" or "FLOAT" are special values for fields on the node.
        The type can be a list for selection.

        Returns: `dict`:
            - Key input_fields_group (`string`): Can be either required, hidden or optional. A node class must have property `required`
            - Value input_fields (`dict`): Contains input fields config:
                * Key field_name (`string`): Name of a entry-point method's argument
                * Value field_config (`tuple`):
                    + First value is a string indicate the type of field or a list for selection.
                    + Secound value is a config for type "INT", "STRING" or "FLOAT".
        """
        return {
            "required": {
                "image_tensor": ("IMAGE",),
                "mask_tensor": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    # RETURN_NAMES = ("image_output_name",)

    FUNCTION = "cut_mask_area"

    # OUTPUT_NODE = False

    CATEGORY = "my_node"

    def cut_mask_area(self, image_tensor, mask_tensor):
        print(f"输入图像形状：{image_tensor.shape},{mask_tensor.shape}")

        image_ori_pil = imagetensor2pil(image_tensor)
        image_mask_pil = imagetensor2pil(mask_tensor)

        # 将 PIL 图像转换为 OpenCV 格式
        image_ori_cv = pil2opencv(image_ori_pil)
        image_mask_cv = pil2opencv(image_mask_pil)

        # 灰度图片
        ori = cv2.cvtColor(image_ori_cv, cv2.COLOR_BGR2GRAY)
        mask = cv2.cvtColor(image_mask_cv, cv2.COLOR_BGR2GRAY)

        # 找到mask中白色区域的轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        white_contour = max(contours, key=cv2.contourArea)

        # 计算白色区域外接矩形
        x, y, w, h = cv2.boundingRect(white_contour)
        print("x, y, w, h", x, y, w, h)

        cut = image_ori_cv[y : y + h, x : x + w]
        print(f"输入图像形状：{cut.shape}")

        # cv2.namedWindow("cut1", 0)
        # cv2.resizeWindow("cut1", 640, 640)
        # cv2.imshow('cut1', cut)

        cut_pil = opencv2pil(cut)

        cut_tensor = pil2imagetensor(cut_pil)

        return (cut_tensor,)

    """
        The node will always be re executed if any of the inputs change but
        this method can be used to force the node to execute again even when the inputs don't change.
        You can make this node return a number or a string. This value will be compared to the one returned the last time the node was
        executed, if it is different the node will be executed again.
        This method is used in the core repo for the LoadImage node where they return the image hash as a string, if the image hash
        changes between executions the LoadImage node is executed again.
    """
    # @classmethod
    # def IS_CHANGED(s, image, string_field, int_field, float_field, print_to_screen):
    #    return ""


class Mask_replace:
    def __init__(self):
        pass

    upscale_methods = [
        "nearest-exact",
        "bilinear",
        "area",
        "bicubic",
        "lanczos",
        "none",
    ]

    @classmethod
    def INPUT_TYPES(s):
        """ """
        return {
            "required": {
                "image_tensor": ("IMAGE",),
                "mask_tensor": ("IMAGE",),
                "replace_tensor": ("IMAGE",),
                "upscale_method": (s.upscale_methods,),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    # RETURN_NAMES = ("image_output_name",)

    FUNCTION = "replace_mask_area"

    # OUTPUT_NODE = False

    CATEGORY = "my_node"

    def replace_mask_area(
        self, image_tensor, mask_tensor, replace_tensor, upscale_method
    ):
        print(
            f"输入图像形状：{image_tensor.shape},{mask_tensor.shape},{replace_tensor.shape}"
        )

        image_ori_pil = imagetensor2pil(image_tensor)
        image_mask_pil = imagetensor2pil(mask_tensor)
        image_replace_pil = imagetensor2pil(replace_tensor)

        # 将 PIL 图像转换为 OpenCV 格式
        image_ori_cv = pil2opencv(image_ori_pil)
        image_mask_cv = pil2opencv(image_mask_pil)
        image_replace_cv = pil2opencv(image_replace_pil)

        # cv2.namedWindow("image_mask_cv", 0)
        # cv2.resizeWindow("image_mask_cv", 640, 640)
        # cv2.imshow('image_mask_cv',image_mask_cv)

        # 灰度图片
        mask = cv2.cvtColor(image_mask_cv, cv2.COLOR_BGR2GRAY)
        # cv2.namedWindow("mask", 0)
        # cv2.resizeWindow("mask", 640, 640)
        # cv2.imshow('mask',mask)

        # 找到掩码图中白色区域的轮廓
        _, thresh = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        # cv2.namedWindow("thresh", 0)
        # cv2.resizeWindow("thresh", 640, 640)
        # cv2.imshow('thresh', thresh)
        # cv2.waitKey()
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        print("contours", len(contours))
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        image_new = image_ori_cv.copy()

        # 假设只有一个轮廓，即白色区域
        if len(contours) > 0:
            # 获取最小外接矩形
            rect = cv2.boundingRect(contours[0])
            x, y, w, h = rect
            print("rect", rect)

            # 调整贴图的大小
            if upscale_method == "area":
                new_resized = cv2.resize(
                    image_replace_cv, (w, h), interpolation=cv2.INTER_AREA
                )
            elif upscale_method == "nearest-exact":
                new_resized = cv2.resize(
                    image_replace_cv, (w, h), interpolation=cv2.INTER_NEAREST
                )
            elif upscale_method == "bilinear":
                new_resized = cv2.resize(
                    image_replace_cv, (w, h), interpolation=cv2.INTER_LINEAR
                )
            elif upscale_method == "bicubic":
                new_resized = cv2.resize(
                    image_replace_cv, (w, h), interpolation=cv2.INTER_CUBIC
                )
            elif upscale_method == "lanczos":
                new_resized = cv2.resize(
                    image_replace_cv, (w, h), interpolation=cv2.INTER_CUBIC
                )
            else:
                new_resized = cv2.resize(image_replace_cv, (w, h))

            # 在原图的掩码区域粘贴贴图
            image_new[y : y + h, x : x + w] = new_resized

            # cv2.namedWindow("new", 0)
            # cv2.resizeWindow("new", 640, 640)
            # cv2.imshow('new', image_ori_cv)
            # cv2.waitKey()

        new_pil = opencv2pil(image_new)

        new_tensor = pil2imagetensor(new_pil)

        return (new_tensor,)

    """
        The node will always be re executed if any of the inputs change but
        this method can be used to force the node to execute again even when the inputs don't change.
        You can make this node return a number or a string. This value will be compared to the one returned the last time the node was
        executed, if it is different the node will be executed again.
        This method is used in the core repo for the LoadImage node where they return the image hash as a string, if the image hash
        changes between executions the LoadImage node is executed again.
    """
    # @classmethod
    # def IS_CHANGED(s, image, string_field, int_field, float_field, print_to_screen):
    #    return ""


class Mask_replace2:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        """ """
        return {
            "required": {
                "image_tensor": ("IMAGE",),
                "mask_tensor": ("IMAGE",),
                "replace_tensor": ("IMAGE",),
                "replace_mask_tensor": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    # RETURN_NAMES = ("image_output_name",)

    FUNCTION = "replace_mask_area"

    # OUTPUT_NODE = False

    CATEGORY = "my_node"

    def replace_mask_area(
        self, image_tensor, mask_tensor, replace_tensor, replace_mask_tensor
    ):
        print(
            f"输入图像形状：{image_tensor.shape},{mask_tensor.shape},{replace_tensor.shape},{replace_mask_tensor.shape}"
        )

        image_ori_pil = imagetensor2pil(image_tensor)
        image_mask_pil = imagetensor2pil(mask_tensor)
        image_replace_pil = imagetensor2pil(replace_tensor)
        image_replace_mask_pil = imagetensor2pil(replace_mask_tensor)

        # Convert PIL images to OpenCV format
        image_ori_cv = pil2opencv(image_ori_pil)
        image_mask_cv = pil2opencv(image_mask_pil)
        image_replace_cv = pil2opencv(image_replace_pil)
        replace_mask_cv = pil2opencv(image_replace_mask_pil)

        # Convert mask image to grayscale
        mask = cv2.cvtColor(image_mask_cv, cv2.COLOR_BGR2GRAY)

        # Find contours in the mask image
        _, thresh = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        print("contours", len(contours))
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        image_new = image_ori_cv.copy()

        # Assume there is at least one contour
        if len(contours) > 0:
            # Get the bounding rectangle
            rect = cv2.boundingRect(contours[0])
            x, y, w, h = rect
            print("rect", rect)

            # Resize the replace image and its mask
            new_resized = cv2.resize(
                image_replace_cv, (w, h), interpolation=cv2.INTER_AREA
            )
            replace_mask_resized = cv2.resize(
                replace_mask_cv, (w, h), interpolation=cv2.INTER_AREA
            )

            # Convert the mask to grayscale
            replace_mask_gray = cv2.cvtColor(replace_mask_resized, cv2.COLOR_BGR2GRAY)

            # Threshold the mask to binary
            _, replace_mask_binary = cv2.threshold(
                replace_mask_gray, 127, 255, cv2.THRESH_BINARY
            )

            # Inverse mask
            replace_mask_inv = cv2.bitwise_not(replace_mask_binary)

            # Mask the replace image
            masked_replace = cv2.bitwise_and(
                new_resized, new_resized, mask=replace_mask_binary
            )

            # Get the region of interest from the original image
            roi = image_new[y : y + h, x : x + w]

            # Mask the ROI
            masked_roi = cv2.bitwise_and(roi, roi, mask=replace_mask_inv)

            # Combine the masked images
            blended = cv2.add(masked_replace, masked_roi)

            # Place the blended image back into the original image
            image_new[y : y + h, x : x + w] = blended

        new_pil = opencv2pil(image_new)
        new_tensor = pil2imagetensor(new_pil)

        return (new_tensor,)


class Area_replace:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        """ """
        return {
            "required": {
                "image_tensor": ("IMAGE",),
                "xyxy": (
                    "FLOAT",
                    {
                        "default": [1.0, 2.0, 3.0, 4.0],
                        "min": 0.0,
                        "max": 10.0,
                        "step": 0.01,
                        "round": 0.001,  # The value represeting the precision to round to, will be set to the step value by default. Can be set to False to disable rounding.
                        "display": "number",
                    },
                ),
                "replace_tensor": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    # RETURN_NAMES = ("image_output_name",)

    FUNCTION = "replace_image_area"

    # OUTPUT_NODE = False

    CATEGORY = "my_node"

    def replace_image_area(self, image_tensor, replace_tensor):
        return (image_tensor,)

    # def __init__(self):
    #     pass
    #
    # @classmethod
    # def INPUT_TYPES(s):
    #     """
    #     """
    #     return {
    #         "required": {
    #             "image_tensor": ("IMAGE",),
    #             "xyxy": ("FLOAT",),
    #             "replace_tensor": ("IMAGE",),
    #         },
    #     }
    #
    # RETURN_TYPES = ("IMAGE",)
    # # RETURN_NAMES = ("image_output_name",)
    #
    # FUNCTION = "replace_image_area"
    #
    # # OUTPUT_NODE = False
    #
    # CATEGORY = "my_node"
    #
    # def replace_image_area(self, image_tensor, xyxy,replace_tensor):
    #     print(f"输入图像形状：{image_tensor.shape},xyxy,{replace_tensor.shape}")
    #
    #
    #     image_ori_pil = imagetensor2pil(image_tensor)
    #     image_replace_pil = imagetensor2pil(replace_tensor)
    #
    #     # 将 PIL 图像转换为 OpenCV 格式
    #     image_ori_cv = pil2opencv(image_ori_pil)
    #     image_replace_cv = pil2opencv(image_replace_pil)
    #
    #
    #     image_new = image_ori_cv.copy()
    #
    #     # 解析当前边界框的坐标
    #     x1, y1, x2, y2 = xyxy
    #
    #     w = x2 - x1
    #     h = y2 - y1
    #
    #     # 调整贴图的大小
    #     new_resized = cv2.resize(image_replace_cv, (w, h))
    #
    #     # 在原图的掩码区域粘贴贴图
    #     image_new[y1:y2, x1:x2] = new_resized
    #
    #         # cv2.namedWindow("new", 0)
    #         # cv2.resizeWindow("new", 640, 640)
    #         # cv2.imshow('new', image_ori_cv)
    #         #cv2.waitKey()
    #
    #     new_pil = opencv2pil(image_new)
    #
    #     new_tensor = pil2imagetensor(new_pil)
    #
    #     return (new_tensor,)

    # @classmethod
    # def IS_CHANGED(s, image, string_field, int_field, float_field, print_to_screen):
    #    return ""


class Auto_readimg:
    def __init__(self):
        # self.index_file = r'./image_index.txt'
        pass

    @classmethod
    def INPUT_TYPES(s):
        """ """
        return {
            "required": {
                "image_folder": (
                    "STRING",
                    {"default": "X://path/to/images", "vhs_path_extensions": []},
                ),
                "index_file_path": (
                    "STRING",
                    {
                        "default": "/home/workspace/CV_group/ComfyUI/custom_nodes/Comfyui-Mynode-pf/image_index.txt",
                        "vhs_path_extensions": [],
                    },
                ),
                "MASK_FLAG": (
                    "BOOLEAN",
                    {"default": False, "label_on": "yes", "label_off": "no"},
                ),
                "MASK_NAME": ("STRING", {"default": "1.jpg"}),
                "API_FLAG": (
                    "BOOLEAN",
                    {"default": False, "label_on": "yes", "label_off": "no"},
                ),
                "image_path": (
                    "STRING",
                    {"default": "X://path/to/images/1.jpg", "vhs_path_extensions": []},
                ),
                "seed": (
                    "INT",
                    {
                        "default": -1,
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = (
        "IMAGE",
        "image_name",
    )

    FUNCTION = "Auto_readimg"

    # OUTPUT_NODE = False

    CATEGORY = "my_node"

    def Auto_readimg(
        self,
        image_folder,
        index_file_path,
        seed,
        MASK_FLAG,
        MASK_NAME,
        API_FLAG,
        image_path,
    ):
        select = seed

        if API_FLAG == False:
            if MASK_FLAG == False:
                index_file = index_file_path
                print("index_file", index_file)
                images = get_image_list(image_folder)

                if not images:
                    print("没有找到图片。")
                    return None, None

                image_folder_stored, index = read_index_and_folder(index_file)

                # 如果文件夹路径改变，重置索引为0
                if image_folder != image_folder_stored:
                    index = 0

                # 如果索引超出范围，则重置为0
                if index >= len(images):
                    index = 0

                image_path = os.path.join(image_folder, images[index])
                image_name = os.path.basename(image_path)
                img = Image.open(image_path)

                # xml_name =

                # img.show()

                # 更新索引和文件夹路径
                index += 1
                update_index_and_folder(index_file, image_folder, index)

                image_tensor = pil2imagetensor(img)

            else:
                mask_img_path = os.path.join(image_folder, MASK_NAME)
                print(mask_img_path)
                print(MASK_NAME)
                image_name = MASK_NAME
                img = Image.open(mask_img_path)
                image_tensor = pil2imagetensor(img)

        else:
            img = Image.open(image_path)
            image_tensor = pil2imagetensor(img)
            image_name = os.path.basename(image_path)

        return (image_tensor, image_name)

    # def __init__(self):
    #     pass
    #
    # @classmethod
    # def INPUT_TYPES(s):
    #     """
    #     """
    #     return {
    #         "required": {
    #             "image_tensor": ("IMAGE",),
    #             "xyxy": ("FLOAT",),
    #             "replace_tensor": ("IMAGE",),
    #         },
    #     }
    #
    # RETURN_TYPES = ("IMAGE",)
    # # RETURN_NAMES = ("image_output_name",)
    #
    # FUNCTION = "replace_image_area"
    #
    # # OUTPUT_NODE = False
    #
    # CATEGORY = "my_node"
    #
    # def replace_image_area(self, image_tensor, xyxy,replace_tensor):
    #     print(f"输入图像形状：{image_tensor.shape},xyxy,{replace_tensor.shape}")
    #
    #
    #     image_ori_pil = imagetensor2pil(image_tensor)
    #     image_replace_pil = imagetensor2pil(replace_tensor)
    #
    #     # 将 PIL 图像转换为 OpenCV 格式
    #     image_ori_cv = pil2opencv(image_ori_pil)
    #     image_replace_cv = pil2opencv(image_replace_pil)
    #
    #
    #     image_new = image_ori_cv.copy()
    #
    #     # 解析当前边界框的坐标
    #     x1, y1, x2, y2 = xyxy
    #
    #     w = x2 - x1
    #     h = y2 - y1
    #
    #     # 调整贴图的大小
    #     new_resized = cv2.resize(image_replace_cv, (w, h))
    #
    #     # 在原图的掩码区域粘贴贴图
    #     image_new[y1:y2, x1:x2] = new_resized
    #
    #         # cv2.namedWindow("new", 0)
    #         # cv2.resizeWindow("new", 640, 640)
    #         # cv2.imshow('new', image_ori_cv)
    #         #cv2.waitKey()
    #
    #     new_pil = opencv2pil(image_new)
    #
    #     new_tensor = pil2imagetensor(new_pil)
    #
    #     return (new_tensor,)

    # @classmethod
    # def IS_CHANGED(s, image, string_field, int_field, float_field, print_to_screen):
    #    return ""


def parse_xml(xml_path):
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


def get_xml_img_extension(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    # 获取 filename 元素的文本内容
    filename = root.find("filename").text

    # 使用 os.path.splitext 获取文件扩展名
    _, file_extension = os.path.splitext(filename)

    return file_extension


def expand_box(box, padding, img_width, img_height):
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


def make_square(box, img_width, img_height):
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


def make_169square(box, img_width, img_height, aspect_ratio):
    x_min, y_min, x_max, y_max = box
    w = x_max - x_min
    h = y_max - y_min
    max_side = max(w, h)

    # aspect_ratio = 1.777778

    # 保持高度不变，计算新的宽度
    new_w = h * aspect_ratio

    # 根据新的宽度调整x_min和x_max
    # 计算新的x_min和x_max，使得box居中
    center_x = (x_min + x_max) / 2
    x_min = int(center_x - new_w / 2)
    x_max = int(center_x + new_w / 2)

    # 确保x_min和x_max不超出图像边界
    x_min = max(0, x_min)
    x_max = min(img_width, x_max)

    # 如果调整后的x_min和x_max导致宽度不足，需要调整x_min和x_max
    if x_max - x_min < new_w:
        if x_min == 0:
            x_max = int(new_w)
        elif x_max == img_width:
            x_min = int(img_width - new_w)

    return x_min, y_min, x_max, y_max


def crop_and_save(img, box, output_folder="", img_name=""):
    x_min, y_min, x_max, y_max = box
    cropped_img = img[y_min:y_max, x_min:x_max]
    return cropped_img
    # cv2.imwrite(os.path.join(output_folder, img_name), cropped_img)


def calculate_new_coordinates(A, B):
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


class Auto_read_imgxml:
    def __init__(self):
        # self.index_file = r'./image_index.txt'
        pass

    @classmethod
    def INPUT_TYPES(s):
        """ """
        return {
            "required": {
                "image_folder": (
                    "STRING",
                    {"default": "X://path/to/images", "vhs_path_extensions": []},
                ),
                "index_file_path": (
                    "STRING",
                    {
                        "default": "/home/workspace/CV_group/ComfyUI/custom_nodes/Comfyui-Mynode-pf/image_index.txt",
                        "vhs_path_extensions": [],
                    },
                ),
                "API_FLAG": (
                    "BOOLEAN",
                    {"default": False, "label_on": "yes", "label_off": "no"},
                ),
                "image_path": (
                    "STRING",
                    {"default": "X://path/to/images/1.jpg", "vhs_path_extensions": []},
                ),
                "xml_path": (
                    "STRING",
                    {"default": "X://path/to/images/1.xml", "vhs_path_extensions": []},
                ),
                "force_square": (
                    "BOOLEAN",
                    {"default": True, "label_on": "yes", "label_off": "no"},
                ),
                "aspect_ratio": (
                    "FLOAT",
                    {"default": 1.778, "min": 1, "max": 2, "step": 0.01},
                ),
                "ith": ("INT", {"default": 0, "min": 0, "max": 999, "step": 1}),
                "padding": (
                    "FLOAT",
                    {"default": 0.1, "min": 0.0, "max": 1.5, "step": 0.1},
                ),
                "seed": (
                    "INT",
                    {
                        "default": -1,
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "cut_img", "mask_img")

    FUNCTION = "Auto_read_imgxml"

    # OUTPUT_NODE = False

    CATEGORY = "my_node"

    def Auto_read_imgxml(
        self,
        image_folder,
        index_file_path,
        API_FLAG,
        image_path,
        xml_path,
        padding,
        force_square,
        aspect_ratio,
        ith,
        seed,
    ):
        select = seed
        # force_square = True

        if API_FLAG == False:
            index_file = index_file_path
            print("index_file", index_file)
            xmls = get_xml_list(image_folder)

            if not xmls:
                print("没有找到图片。")
                return None, None, None

            image_folder_stored, index = read_index_and_folder(index_file)

            # print(image_folder,image_folder_stored)

            # 如果文件夹路径改变，重置索引为0
            if image_folder != image_folder_stored:
                index = 0

            # 如果索引超出范围，则重置为0
            if index >= len(xmls):
                index = 0

            xml_path = os.path.join(image_folder, xmls[index])
            xml_name = os.path.basename(xml_path)

            # extension = get_xml_img_extension(xml_path)
            if os.path.exists(os.path.join(image_folder, xml_name[:-4] + ".png")):
                extension = ".png"
            else:
                extension = ".jpg"

            # image_path = os.path.join(image_folder, xml_name[:-4] + extension)
            if os.path.exists(image_path):
                pass
            else:
                image_path = os.path.join(image_folder, xml_name[:-4] + extension)
            image_name = os.path.basename(image_path)

            print("image_path", image_path)
            img = cv_imread(image_path)
            boxes = parse_xml(xml_path)

            num = min(len(boxes) - 1, ith)

            box = boxes[num]

            if force_square == True:
                square_box = make_169square(
                    box, img.shape[1], img.shape[0], aspect_ratio
                )
            else:
                square_box = box

            expanded_box = expand_box(square_box, padding, img.shape[1], img.shape[0])

            cropped_img = crop_and_save(img, expanded_box)
            # img.show()

            # 更新索引和文件夹路径
            index += 1
            update_index_and_folder(index_file, image_folder, index)

        else:
            img = cv_imread(image_path)
            boxes = parse_xml(xml_path)

            num = min(len(boxes) - 1, ith)
            box = boxes[num]
            print("box", box)
            if force_square == True:
                square_box = make_169square(
                    box, img.shape[1], img.shape[0], aspect_ratio
                )
            else:
                square_box = box

            expanded_box = expand_box(square_box, padding, img.shape[1], img.shape[0])

            print("expanded_box", expanded_box, img.shape[1], img.shape[0])

            cropped_img = crop_and_save(img, expanded_box)

        mask = np.zeros_like(img[:, :, 0])
        cropped_mask_box = np.zeros_like(cropped_img[:, :, 0])
        # 在掩码上绘制白色矩形

        x1, y1, x2, y2 = expanded_box
        mask[y1:y2, x1:x2] = 255

        x1, y1, x2, y2 = calculate_new_coordinates(box, expanded_box)
        cropped_mask_box[y1:y2, x1:x2] = 255

        img = opencv2pil(img)
        cropped_img = opencv2pil(cropped_img)
        image_tensor = pil2imagetensor(img)
        cropped_img_tensor = pil2imagetensor(cropped_img)

        cropped_mask_img = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
        cropped_mask_img = torch.from_numpy(
            cropped_mask_img.astype(np.float32) / 255.0
        ).unsqueeze(0)

        return (image_tensor, cropped_img_tensor, cropped_mask_img)


class AutoReadImgXml:
    # 常量定义
    DEFAULT_IMAGE_EXTENSIONS = (".png", ".jpg")
    MASK_WHITE_VALUE = 255
    DEFAULT_ASPECT_RATIO = 1.778
    DEFAULT_INDEX_FILE_PATH = "/home/workspace/CV_group/ComfyUI/custom_nodes/Comfyui-Mynode-pf/image_index.txt"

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
                        "default": s.DEFAULT_INDEX_FILE_PATH,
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

    def _load_image_and_xml(self, image_path, xml_path):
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
        self, box, img_width, img_height, force_square, aspect_ratio, padding
    ):
        """处理box：正方形转换 + 扩展"""
        if force_square:
            square_box = make_169square(box, img_width, img_height, aspect_ratio)
        else:
            square_box = box
        return expand_box(square_box, padding, img_width, img_height)

    def _get_image_path_from_xml(self, image_folder, xml_path):
        """从XML路径推导图片路径（自动匹配后缀）"""
        xml_basename = os.path.splitext(os.path.basename(xml_path))[0]
        for ext in self.DEFAULT_IMAGE_EXTENSIONS:
            candidate_path = os.path.join(image_folder, xml_basename + ext)
            if os.path.exists(candidate_path):
                return candidate_path
        raise FileNotFoundError(
            f"未找到{xml_basename}对应的图片文件（支持格式：{self.DEFAULT_IMAGE_EXTENSIONS}）"
        )

    def _mask_to_tensor(self, mask):
        """单通道掩码转3通道Tensor（归一化）"""
        mask_3ch = np.repeat(mask[:, :, np.newaxis], 3, axis=-1)
        return torch.from_numpy(
            mask_3ch.astype(np.float32) / self.MASK_WHITE_VALUE
        ).unsqueeze(0)

    def process(
        self,
        image_folder,
        index_file_path,
        API_FLAG,
        image_path,
        xml_path,
        padding,
        force_square,
        aspect_ratio,
        ith,
        seed,
    ):
        # 参数合法性校验
        if ith < 0:
            raise ValueError(f"ith参数不能为负数（当前值：{ith}）")
        if not (0.0 <= padding <= 1.5):
            raise ValueError(f"padding参数需在0.0~1.5之间（当前值：{padding}）")

        # 分支逻辑：API模式 / 索引模式
        if not API_FLAG:
            # 索引模式：校验文件夹 + 读取XML列表
            if not os.path.isdir(image_folder):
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
            xml_path = os.path.join(image_folder, xmls[index])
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
        cropped_img = crop_and_save(img, expanded_box)

        # 生成掩码
        mask = np.zeros_like(img[:, :, 0])
        cropped_mask_box = np.zeros_like(cropped_img[:, :, 0])

        x1, y1, x2, y2 = expanded_box
        mask[y1:y2, x1:x2] = self.MASK_WHITE_VALUE

        x1, y1, x2, y2 = calculate_new_coordinates(box, expanded_box)
        cropped_mask_box[y1:y2, x1:x2] = self.MASK_WHITE_VALUE

        # 转换为ComfyUI Tensor格式
        image_tensor = pil2imagetensor(opencv2pil(img))
        cropped_img_tensor = pil2imagetensor(opencv2pil(cropped_img))
        mask_tensor = self._mask_to_tensor(mask)

        return (image_tensor, cropped_img_tensor, mask_tensor)


class Auto_read_imgxml_all:
    def __init__(self):
        # self.index_file = r'./image_index.txt'
        pass

    @classmethod
    def INPUT_TYPES(s):
        """ """
        return {
            "required": {
                "image_folder": (
                    "STRING",
                    {"default": "X://path/to/images", "vhs_path_extensions": []},
                ),
                "index_file_path": (
                    "STRING",
                    {
                        "default": "/home/workspace/CV_group/ComfyUI/custom_nodes/Comfyui-Mynode-pf/image_index.txt",
                        "vhs_path_extensions": [],
                    },
                ),
                "API_FLAG": (
                    "BOOLEAN",
                    {"default": False, "label_on": "yes", "label_off": "no"},
                ),
                "image_path": (
                    "STRING",
                    {"default": "X://path/to/images/1.jpg", "vhs_path_extensions": []},
                ),
                "xml_path": (
                    "STRING",
                    {"default": "X://path/to/images/1.xml", "vhs_path_extensions": []},
                ),
                "seed": (
                    "INT",
                    {
                        "default": -1,
                    },
                ),
            },
        }

    RETURN_TYPES = (
        "IMAGE",
        "IMAGE",
    )
    RETURN_NAMES = ("image", "mask_img")

    FUNCTION = "Auto_read_imgxml_all"

    # OUTPUT_NODE = False

    CATEGORY = "my_node"

    def Auto_read_imgxml_all(
        self, image_folder, index_file_path, API_FLAG, image_path, xml_path, seed
    ):
        select = seed

        if API_FLAG == False:
            index_file = index_file_path
            print("index_file", index_file)
            xmls = get_xml_list(image_folder)

            if not xmls:
                print("没有找到图片。")
                return None, None, None

            image_folder_stored, index = read_index_and_folder(index_file)

            # print(image_folder,image_folder_stored)
            print("index", index)

            # 如果文件夹路径改变，重置索引为0
            if image_folder != image_folder_stored:
                index = 0

            # 如果索引超出范围，则重置为0
            if index >= len(xmls):
                index = 0

            xml_path = os.path.join(image_folder, xmls[index])
            xml_name = os.path.basename(xml_path)
            extension = get_xml_img_extension(xml_path)
            # image_path = os.path.join(image_folder, xml_name[:-4] + extension)
            if os.path.exists(image_path):
                pass
            else:
                image_path = os.path.join(image_folder, xml_name[:-4] + extension)
            image_name = os.path.basename(image_path)

            print("image_path", image_path)
            img = cv_imread(image_path)
            boxes = parse_xml(xml_path)

            # img.show()

            # 更新索引和文件夹路径
            index += 1
            update_index_and_folder(index_file, image_folder, index)

        else:
            img = cv_imread(image_path)
            img_name = os.path.basename(image_path)

            boxes = parse_xml(xml_path)

        mask = np.zeros_like(img[:, :, 0])
        # 在掩码上绘制白色矩形

        for box in boxes:
            x1, y1, x2, y2 = box
            mask[y1:y2, x1:x2] = 255

        img = opencv2pil(img)
        image_tensor = pil2imagetensor(img)

        mask_img = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
        mask_img_tensor = torch.from_numpy(
            mask_img.astype(np.float32) / 255.0
        ).unsqueeze(0)

        return (image_tensor, mask_img_tensor)


class random_read_imgtxt:
    def __init__(self):
        # self.index_file = r'./image_index.txt'
        pass

    @classmethod
    def INPUT_TYPES(s):
        """ """
        return {
            "required": {
                "image_folder": (
                    "STRING",
                    {"default": "X://path/to/images", "vhs_path_extensions": []},
                ),
                "seed": (
                    "INT",
                    {
                        "default": -1,
                    },
                ),
            },
        }

    RETURN_TYPES = (
        "IMAGE",
        "STRING",
    )
    RETURN_NAMES = (
        "image",
        "prompt",
    )

    FUNCTION = "random_read_imgtxt"

    # OUTPUT_NODE = False

    CATEGORY = "my_node"

    def random_read_imgtxt(self, image_folder, seed):
        select = seed

        # 查找所有图片
        images = find_images(image_folder)

        if not images:
            print("没有找到任何图片文件。")
            return

        # 随机选择一个图片
        selected_image = random.choice(images)
        print(f"选中的图片: {selected_image}")
        img = cv_imread(selected_image)

        # 检查是否存在同名的txt文件
        txt_path = os.path.splitext(selected_image)[0] + ".txt"
        if os.path.exists(txt_path):
            content = read_txt_file(txt_path)
            print(f"对应的txt文件内容:\n{content}")
        else:
            content = ""
            print("没有找到对应的txt文件。")

        img = opencv2pil(img)
        image_tensor = pil2imagetensor(img)

        return (image_tensor, str(content))


# A dictionary that contains all nodes you want to export with their names
# NOTE: names should be globally unique
NODE_CLASS_MAPPINGS = {
    "Mask_cut": Mask_cut,
    "Mask_replace": Mask_replace,
    "Area_replace": Area_replace,
    "Auto_readimg": Auto_readimg,
    "Auto_read_imgxml": Auto_read_imgxml,
    "Auto_read_imgxml_all": Auto_read_imgxml_all,
    "Mask_replace2": Mask_replace2,
    "random_read_imgtxt": random_read_imgtxt,
}

# A dictionary that contains the friendly/humanly readable titles for the nodes
NODE_DISPLAY_NAME_MAPPINGS = {
    "Mask_cut": "Mask_area_cut",
    "Mask_replace": "Mask_area_replace",
    "Area_replace": "Image_area_replace",
    "auto_readimg": "Auto_readimg",
    "auto_read_imgxml": "Auto_read_imgxml",
    "auto_read_imgxml_all": "Auto_read_imgxml_all",
    "Mask_replace2": "Mask_area_replace2",
    "random_read_imgtxt": "Random_img_with_txt",
}


if __name__ == "__main__":
    image_folder = r"/home/workspace/wangrui/lora-scripts/train/新异1/新异伪装1/5_zkz"
    # index_file_path = r'D:\AI\stabeldiffusion\ComfyUI\ComfyUI-aki-v1.3.1\ComfyUI-aki-v1.3\custom_nodes\Comfyui-Mynode\image_index.txt'
    # API_FLAG = True
    # image_path = r'D:\AI\stabeldiffusion\ComfyUI\test\test\xxxx.png'
    # xml_path = r'D:\AI\stabeldiffusion\ComfyUI\test\test\xxxx.xml'
    random_read_imgtxt.random_read_imgtxt(image_folder, image_folder, 245)

    # image_dir = r'D:\AI\stabeldiffusion\ComfyUI\test'

    # ori_img = os.path.join(image_dir, 'ori_00001_.png')
    # mask_img = os.path.join(image_dir, 'mask_ori_00001_.png')
    # save_img = os.path.join(image_dir, 'cut.png')

    # image = PILImage.open(ori_img).convert('RGB')
    # image_tensor = pil2imagetensor(image)

    # mask = PILImage.open(mask_img).convert('RGB')
    # mask_tensor = pil2imagetensor(mask)

    # #image_tensor = image

    # image_ori_pil = imagetensor2pil(image_tensor)

    # cut = Mask_cut.cut_mask_area(image_tensor,image_tensor,mask_tensor)
    # replace_tensor = image_tensor
    # upscale_methods = 'area'
    # Mask_replace.replace_mask_area(image_tensor,image_tensor, mask_tensor, replace_tensor, upscale_methods)

    # image = imagetensor2opencv(cut[0])
    # cv2.namedWindow("cut", 0)
    # cv2.resizeWindow("cut", 640, 640)
    # cv2.imshow('cut', image)
    # cv2.waitKey()
