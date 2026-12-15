import warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from ultralytics import YOLO
# import os
# os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

if __name__ == '__main__':
    model = YOLO(str(Path(__file__).resolve().parent / 'yolo-dsb.yaml'))
    model.train(data='path/to/data.yaml',
                imgsz=768,
                epochs=300,
                single_cls=True,
                patience=300,
                batch=8,
                device=0,
                iou_type='Shape-iou',
                Inner_iou=True,
                Focaler=False,
                )
