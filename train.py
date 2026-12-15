import warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from ultralytics import YOLO
# import os
# os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

if __name__ == '__main__':
    model = YOLO(str(Path(__file__).resolve().parent / 'yolo-dsb.yaml'))  # 默认以m训练
    model.train(data=str(Path(__file__).resolve().parent / 'tailwater_only.yaml'),  # 数据集路径
                imgsz=768,  # 输入图像大小
                epochs=300,  # 训练次数
                single_cls=True,  # 多类别设置False
                patience=300,
                batch=8,
                device=0,
                iou_type='Shape-iou',
                Inner_iou=True,
                Focaler=False,
                )
