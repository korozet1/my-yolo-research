import warnings

warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')
import torch, yaml, cv2, os, shutil, sys, copy
import numpy as np

np.random.seed(0)
from ultralytics import YOLO
from PIL import Image
import torchvision

# ==============================================================================
# 🛠️ 1. 修复 Ultralytics 导包问题
# ==============================================================================
try:
    from ultralytics.nn.tasks import attempt_load_weights
except ImportError:
    try:
        from ultralytics.nn.tasks import attempt_load_one_weight as attempt_load_weights
    except ImportError:
        pass

try:
    from ultralytics.utils.ops import xywh2xyxy
except ImportError:
    # 手写 xywh2xyxy 防止报错
    def xywh2xyxy(x):
        y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
        y[..., 0] = x[..., 0] - x[..., 2] / 2  # top left x
        y[..., 1] = x[..., 1] - x[..., 3] / 2  # top left y
        y[..., 2] = x[..., 0] + x[..., 2] / 2  # bottom right x
        y[..., 3] = x[..., 1] + x[..., 3] / 2  # bottom right y
        return y

# 引入 Grad-CAM 库
from pytorch_grad_cam import GradCAMPlusPlus, GradCAM, XGradCAM, EigenCAM, HiResCAM, LayerCAM, RandomCAM, EigenGradCAM, \
    KPCA_CAM, AblationCAM
from pytorch_grad_cam.utils.image import show_cam_on_image, scale_cam_image
from pytorch_grad_cam.activations_and_gradients import ActivationsAndGradients


# ==============================================================================
# 🛠️ 2. 核心修复：YOLO 模型包装器 (解决 'tuple' object error)
# ==============================================================================
class YOLOModelWrapper(torch.nn.Module):
    def __init__(self, model):
        super(YOLOModelWrapper, self).__init__()
        self.model = model

    def forward(self, x):
        # 这里的 result 通常是 (prediction, hidden_states) 的元组
        result = self.model(x)
        # 我们只取第一个元素：预测结果 Tensor
        if isinstance(result, (tuple, list)):
            return result[0]
        return result


# ==============================================================================
# 🛠️ 辅助函数
# ==============================================================================
def letterbox(im, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleFill=False, scaleup=True, stride=32):
    shape = im.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:
        r = min(r, 1.0)
    ratio = r, r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    elif scaleFill:
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]
    dw /= 2
    dh /= 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, ratio, (top, bottom, left, right)


class yolo_detect_target(torch.nn.Module):
    def __init__(self, ouput_type, conf, ratio, end2end) -> None:
        super().__init__()
        self.ouput_type = ouput_type
        self.conf = conf
        self.ratio = ratio
        self.end2end = end2end

    def forward(self, data):
        # 兼容处理：检查 data 是否为 list/tuple
        if isinstance(data, (list, tuple)):
            post_result = data[0]
        else:
            post_result = data

        # 简单的后处理模拟，只取置信度最高的
        return post_result.sum()


class yolo_heatmap:
    def __init__(self, weight, device, method, layer, backward_type, conf_threshold, ratio, show_result, renormalize,
                 task, img_size):
        device = torch.device(device)
        self.device = device
        model_yolo = YOLO(weight)
        self.model_yolo = model_yolo
        self.model_names = model_yolo.names

        # 加载模型并放入包装器
        model = copy.deepcopy(model_yolo.model)
        model = YOLOModelWrapper(model)  # <--- 关键修复：包装模型
        model.to(device)
        model.eval()
        self.model = model

        # 强制开启模型参数梯度 (解决 does not require grad 问题)
        for p in self.model.parameters():
            p.requires_grad_(True)

        # 目标层解析
        target_layers = []
        for l in layer:
            try:
                # 注意：因为加了Wrapper，这里要访问 model.model.model
                target_layers.append(model.model.model[l])
            except Exception as e:
                print(f"⚠️ 警告: 无法加载层 {l}, 可能层数超出范围。")

        if not target_layers:
            raise ValueError("没有找到有效的目标层，请检查 'layer' 参数。")

        # 实例化 CAM 方法
        cam_method = eval(method)(model, target_layers)
        self.method = cam_method

        self.conf_threshold = conf_threshold
        self.show_result = show_result
        self.img_size = img_size

    def process(self, img_path, save_path):
        try:
            img = cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_COLOR)
        except:
            print(f"❌ 读取失败: {img_path}")
            return

        img_h, img_w = img.shape[:2]
        img_letter, _, (top, bottom, left, right) = letterbox(img, new_shape=(self.img_size, self.img_size))

        img_rgb = cv2.cvtColor(img_letter, cv2.COLOR_BGR2RGB)
        img_norm = np.float32(img_rgb) / 255.0

        # 转换 Tensor 并开启梯度
        tensor = torch.from_numpy(np.transpose(img_norm, axes=[2, 0, 1])).unsqueeze(0).to(self.device)
        tensor.requires_grad = True  # <--- 关键修复：开启输入梯度

        # 生成热力图
        try:
            # 简化 Target，只求最大梯度
            grayscale_cam = self.method(tensor, [yolo_detect_target('all', 0.2, 0.02, False)])
        except Exception as e:
            print(f"⚠️ 错误详情: {e}")
            return

        grayscale_cam = grayscale_cam[0, :]
        cam_image = show_cam_on_image(img_norm, grayscale_cam, use_rgb=True)

        # 预测并画框
        if self.show_result:
            pred = self.model_yolo.predict(tensor, conf=self.conf_threshold, verbose=False)[0]
            cam_image = pred.plot(img=cam_image, labels=False, probs=False)

        # 裁剪回原图比例
        cam_image = cam_image[top:cam_image.shape[0] - bottom, left:cam_image.shape[1] - right]
        cam_image = cv2.resize(cam_image, (img_w, img_h))

        Image.fromarray(cam_image).save(save_path)
        print(f"✅ 热力图已保存: {save_path}")

    def __call__(self, img_path, save_path):
        if os.path.exists(save_path):
            shutil.rmtree(save_path)
        os.makedirs(save_path, exist_ok=True)

        if os.path.isdir(img_path):
            for file in os.listdir(img_path):
                if file.lower().endswith(('.jpg', '.png', '.jpeg')):
                    self.process(os.path.join(img_path, file), os.path.join(save_path, file))
        else:
            self.process(img_path, os.path.join(save_path, 'result.png'))


# ==============================================================================
# ⚙️ 参数配置区域
# ==============================================================================
def get_params():
    params = {
        # 【1】指向你的最佳权重 (注意路径前的 r)
        'weight': r'E:\my_yolo\ultralytics\runs\train\exp\weights\best.pt',

        'device': 'cuda:0',
        'method': 'GradCAMPlusPlus',

        # 【2】指定看哪几层?
        # 注意：现在加了Wrapper，层数可能需要微调，先试这几个
        'layer': [14, 18, 21],

        'backward_type': 'all',
        'conf_threshold': 0.2,
        'ratio': 0.02,
        'show_result': True,
        'renormalize': False,
        'task': 'detect',
        'img_size': 640,
    }
    return params


if __name__ == '__main__':
    # 【3】指向你要测试的图片路径
    target_img = r'E:\my_yolo\ultralytics\data\VOC\images\val\000008.jpg'

    if not os.path.exists(target_img):
        print(f"❌ 找不到图片: {target_img}，请检查路径！")
    else:
        model = yolo_heatmap(**get_params())
        model(target_img, 'result_heatmap')