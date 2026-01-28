import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

# onnx onnxsim onnxruntime onnxruntime-gpu

# 导出参数官方详解链接：https://docs.ultralytics.com/modes/export/#usage-examples

if __name__ == '__main__':
    model = YOLO('E:/my_yolo/ultralytics/exp_MyVarifocalLoss+image_weights-2/train/exp/weights/best.pt')
    model.export(format='onnx', simplify=True, opset=13)