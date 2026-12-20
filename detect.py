"""Local COCO-pretrained object detectors and comparable inference timing."""
from functools import lru_cache
from time import perf_counter
from pathlib import Path
import torch
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_320_fpn, FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights,
)
from torchvision.transforms.functional import to_tensor

MODELS = {
    'fasterrcnn_320': {'name':'Faster R-CNN 320 (baseline)', 'factory':fasterrcnn_mobilenet_v3_large_320_fpn, 'weights':FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT, 'description':'Existing lower-resolution baseline.'},
    'fasterrcnn_highres': {'name':'Faster R-CNN high resolution', 'factory':fasterrcnn_mobilenet_v3_large_fpn, 'weights':FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT, 'description':'Higher published COCO accuracy, more CPU work.'},
    'ssdlite': {'name':'SSDLite 320 (small)', 'factory':ssdlite320_mobilenet_v3_large, 'weights':SSDLite320_MobileNet_V3_Large_Weights.DEFAULT, 'description':'Smaller model; may miss difficult objects.'},
    'yolo26n': {'name':'YOLO26n (optional)', 'description':'Lightweight COCO detector; optional Ultralytics dependency and license.'},
}
DEFAULT_MODELS = ('fasterrcnn_320', 'fasterrcnn_highres', 'ssdlite')

@lru_cache(maxsize=len(MODELS))
def load_detector(model_id='fasterrcnn_320'):
    if model_id not in MODELS: raise ValueError(f'Unknown detector: {model_id}')
    if model_id == 'yolo26n':
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError('YOLO26n requires the optional package. Install with: python -m pip install -r requirements-yolo.txt') from exc
        weights_path=Path('runs/yolo26n.pt')
        weights_path.parent.mkdir(parents=True,exist_ok=True)
        model=YOLO(str(weights_path))
        return model, model.names
    spec=MODELS[model_id]; weights=spec['weights']
    model=spec['factory'](weights=weights).eval()
    return model, weights.meta['categories']

def detect_with_timing(image, threshold=0.35, model_id='fasterrcnn_320'):
    if not 0 <= threshold <= 1: raise ValueError('Threshold must be between 0 and 1')
    started=perf_counter(); model, classes=load_detector(model_id); load_seconds=perf_counter()-started
    started=perf_counter()
    if model_id == 'yolo26n':
        with torch.inference_mode(): result=model.predict(source=image.convert('RGB'), conf=threshold, device='cpu', imgsz=640, verbose=False)[0]
        inference_seconds=perf_counter()-started
        detections=[{'label':classes[int(label)], 'score':float(score), 'box':[float(v) for v in box]} for label,score,box in zip(result.boxes.cls.cpu(),result.boxes.conf.cpu(),result.boxes.xyxy.cpu()) if float(score)>=threshold]
    else:
        with torch.inference_mode(): result=model([to_tensor(image.convert('RGB'))])[0]
        inference_seconds=perf_counter()-started
        detections=[{'label':classes[int(label)], 'score':float(score), 'box':[float(v) for v in box]} for label,score,box in zip(result['labels'],result['scores'],result['boxes']) if float(score)>=threshold]
    return {'detections':detections,'load_seconds':load_seconds,'inference_seconds':inference_seconds}

def detect(image, threshold=0.35, model_id='fasterrcnn_320'):
    return detect_with_timing(image,threshold,model_id)['detections']
