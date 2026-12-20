"""Measure local model inference times on the same image; not an accuracy benchmark."""
import argparse, json, statistics
from pathlib import Path
from PIL import Image, ImageOps
import torch
from detect import MODELS, DEFAULT_MODELS, detect_with_timing

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('image'); p.add_argument('--models',nargs='+',choices=MODELS,default=list(DEFAULT_MODELS)); p.add_argument('--runs',type=int,default=3); p.add_argument('--threads',type=int,default=4); p.add_argument('--output'); a=p.parse_args()
    if a.runs<1 or a.threads<1: p.error('runs and threads must be positive')
    torch.set_num_threads(a.threads)
    with Image.open(a.image) as img: image=ImageOps.exif_transpose(img).convert('RGB')
    report={'image_size':list(image.size),'threads':a.threads,'runs':a.runs,'note':'CPU timing excludes loading and drawing; YOLO includes predictor preprocessing and postprocessing; Torchvision includes tensor conversion and model processing. No accuracy measurement.','models':{}}
    for model in a.models:
        first=detect_with_timing(image,model_id=model)
        samples=[detect_with_timing(image,model_id=model)['inference_seconds'] for _ in range(a.runs)]
        report['models'][model]={'load_seconds':first['load_seconds'],'first_inference_seconds':first['inference_seconds'],'warm_inference_seconds':samples,'median_warm_seconds':statistics.median(samples),'detections':first['detections']}
        print(model,report['models'][model],flush=True)
    if a.output:
        path=Path(a.output); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(report,indent=2),encoding='utf-8')
if __name__=='__main__': main()
