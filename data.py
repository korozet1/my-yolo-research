import os
import shutil
import xml.etree.ElementTree as ET
from tqdm import tqdm

# --- 配置区域 ---
# 原始解压路径 (就是刚才你解压生成的那个 VOCdevkit)
raw_voc_path = "data/VOCdevkit"
# 转换后保存的路径 (YOLOv11 会直接读这个)
save_path = "data/VOC"

classes = ["aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "diningtable", "dog",
           "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"]


# ----------------

def convert(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)


def convert_annotation(year, image_id, output_dir):
    in_file = open(f'{raw_voc_path}/VOC{year}/Annotations/{image_id}.xml')
    out_file = open(f'{output_dir}/{image_id}.txt', 'w')
    tree = ET.parse(in_file)
    root = tree.getroot()
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    for obj in root.iter('object'):
        difficult = obj.find('difficult').text
        cls = obj.find('name').text
        if cls not in classes or int(difficult) == 1:
            continue
        cls_id = classes.index(cls)
        xmlbox = obj.find('bndbox')
        b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text), float(xmlbox.find('ymin').text),
             float(xmlbox.find('ymax').text))
        bb = convert((w, h), b)
        out_file.write(str(cls_id) + " " + " ".join([str(a) for a in bb]) + '\n')


def make_dirs():
    for p in [save_path, f"{save_path}/images/train", f"{save_path}/images/val", f"{save_path}/labels/train",
              f"{save_path}/labels/val"]:
        if not os.path.exists(p):
            os.makedirs(p)


def process_set(years, image_set, split_name):
    # image_set: 'trainval' or 'test'
    # split_name: 'train' or 'val' (for YOLO)
    print(f"正在处理 {split_name} 数据...")
    image_ids = []
    for year in years:
        with open(f'{raw_voc_path}/VOC{year}/ImageSets/Main/{image_set}.txt') as f:
            ids = f.read().strip().split()
            for i in ids:
                image_ids.append((year, i))

    for year, image_id in tqdm(image_ids):
        # 1. 复制图片
        src_img = f'{raw_voc_path}/VOC{year}/JPEGImages/{image_id}.jpg'
        dst_img = f'{save_path}/images/{split_name}/{image_id}.jpg'
        shutil.copy(src_img, dst_img)

        # 2. 转换标签
        convert_annotation(year, image_id, f'{save_path}/labels/{split_name}')


if __name__ == "__main__":
    if not os.path.exists(raw_voc_path):
        print(f"错误：找不到路径 {raw_voc_path}，请确认你把压缩包解压到了 raw_data/VOCdevkit")
    else:
        make_dirs()
        # 核心逻辑：
        # 训练集 = 07 trainval + 12 trainval
        process_set(['2007', '2012'], 'trainval', 'train')
        # 验证集(测试集) = 07 test
        process_set(['2007'], 'test', 'val')
        print("搞定！数据已准备好，在 datasets/VOC 目录下")