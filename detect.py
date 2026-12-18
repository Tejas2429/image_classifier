"""COCO-pretrained object detector; recognises people and other objects."""
from functools import lru_cache
import torch
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn, FasterRCNN_MobileNet_V3_Large_320_FPN_Weights
from torchvision.transforms.functional import to_tensor

@lru_cache(maxsize=1)
def load_detector():
    weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
    model=fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights).eval()
    return model, weights.meta['categories']

def detect(image, threshold=0.35):
    model, classes=load_detector()
    with torch.inference_mode(): result=model([to_tensor(image.convert('RGB'))])[0]
    return [{'label':classes[int(label)], 'score':float(score), 'box':[float(v) for v in box]} for label,score,box in zip(result['labels'],result['scores'],result['boxes']) if float(score)>=threshold]
