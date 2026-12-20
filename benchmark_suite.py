"""Benchmark multiple images locally. Latency and predictions, not detection accuracy."""
import argparse, json, platform, statistics, time
from pathlib import Path
import torch
from PIL import Image, ImageOps
from detect import MODELS, DEFAULT_MODELS, detect_with_timing

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', nargs='+'); parser.add_argument('--runs',type=int,default=5)
    parser.add_argument('--threads',type=int,default=4); parser.add_argument('--models',nargs='+',choices=MODELS,default=list(DEFAULT_MODELS)); parser.add_argument('--output',default='runs/suite_report.json')
    args=parser.parse_args()
    if args.runs<1 or args.threads<1: parser.error('runs and threads must be positive')
    torch.set_num_threads(args.threads)
    images=[]
    for filename in args.images:
        with Image.open(filename) as source: images.append((Path(filename).name,ImageOps.exif_transpose(source).convert('RGB')))
    report={'platform':platform.platform(),'torch':torch.__version__,'threads':args.threads,'warm_runs_per_image':args.runs,'threshold':0.35,'timing':'per-call wall time; YOLO includes predictor preprocessing and postprocessing; Torchvision includes tensor conversion and model processing; excludes image decode, loading and display','models':{}}
    for model_id in args.models:
        sample=detect_with_timing(images[0][1],model_id=model_id)
        print(f'{model_id}: loaded in {sample["load_seconds"]:.3f}s, warming and testing',flush=True)
        results=[]; all_times=[]
        for name,image in images:
            detect_with_timing(image,model_id=model_id)
            calls=[detect_with_timing(image,model_id=model_id) for _ in range(args.runs)]
            times=[round(x['inference_seconds']*1000,2) for x in calls]; all_times.extend(times)
            results.append({'image':name,'size':list(image.size),'latency_ms':times,'median_ms':round(statistics.median(times),2),'detections':calls[-1]['detections']})
        sorted_times=sorted(all_times); p95=sorted_times[max(0,__import__('math').ceil(len(sorted_times)*.95)-1)]
        report['models'][model_id]={'load_seconds':round(sample['load_seconds'],3),'median_ms':round(statistics.median(all_times),2),'p95_ms':round(p95,2),'images':results}
        print(f'{model_id}: median {statistics.median(all_times):.1f} ms, p95 {p95:.1f} ms',flush=True)
    path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Saved',path)
if __name__=='__main__': main()
