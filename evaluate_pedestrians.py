"""Compare pretrained detectors on fixed Penn-Fudan images; no training or model selection."""
import argparse, json, random, statistics
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from detect import MODELS, DEFAULT_MODELS, detect_with_timing

def boxes_from_mask(mask):
    values=np.asarray(mask)
    if values.ndim != 2: raise ValueError('Expected indexed instance mask')
    boxes=[]
    for value in np.unique(values):
        if value==0: continue
        ys,xs=np.where(values==value)
        if len(xs): boxes.append([int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)])
    return boxes

def iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0])); h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    intersection=w*h; area_a=max(0,a[2]-a[0])*max(0,a[3]-a[1]); area_b=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return intersection/(area_a+area_b-intersection) if area_a+area_b>intersection else 0.0

def match(detections, ground_truth, iou_threshold=0.5):
    remaining=set(range(len(ground_truth))); tp=fp=0
    for det in sorted(detections,key=lambda d:d['score'],reverse=True):
        candidates=[(iou(det['box'],ground_truth[i]),i) for i in remaining]
        best=max(candidates,default=(0,None))
        if best[0]>=iou_threshold:
            tp+=1; remaining.remove(best[1])
        else: fp+=1
    return tp,fp,len(remaining)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',default='data/PennFudanPed'); p.add_argument('--per-site',type=int,default=20); p.add_argument('--seed',type=int,default=42); p.add_argument('--threshold',type=float,default=.35); p.add_argument('--threads',type=int,default=4); p.add_argument('--output',default='runs/pedestrian_baseline.json'); p.add_argument('--models',nargs='+',choices=MODELS,default=list(DEFAULT_MODELS)); p.add_argument('--exclude-report',help='Exclude image names from an earlier baseline report'); args=p.parse_args()
    if args.per_site<1 or args.threads<1 or not 0<=args.threshold<=1: p.error('Invalid arguments')
    torch.set_num_threads(args.threads); root=Path(args.data); rng=random.Random(args.seed); files=[]
    excluded=set(json.loads(Path(args.exclude_report).read_text(encoding='utf-8'))['selection']['images']) if args.exclude_report else set()
    for prefix in ('FudanPed','PennPed'):
        choices=[f for f in sorted((root/'PNGImages').glob(prefix+'*.png')) if f.name not in excluded]
        if len(choices)<args.per_site: raise ValueError(f'Not enough {prefix} files in {root}')
        files.extend(rng.sample(choices,args.per_site))
    dataset=[]
    for file in files:
        mask_file=root/'PedMasks'/(file.stem+'_mask.png')
        with Image.open(file) as img: image=img.convert('RGB')
        with Image.open(mask_file) as mask: gt=boxes_from_mask(mask)
        dataset.append((file.name,image,gt))
    report={'dataset':'Penn-Fudan pedestrian detection','selection':{'images':[x[0] for x in dataset],'per_site':args.per_site,'seed':args.seed,'excluded_report':args.exclude_report},'settings':{'confidence_threshold':args.threshold,'iou_threshold':.5,'threads':args.threads,'timing':'one warmup image then one pass per image; excludes loading and drawing; YOLO predictor includes preprocessing and postprocessing'},'models':{}}
    for model_id in args.models:
        detect_with_timing(dataset[0][1],args.threshold,model_id)
        counts=Counter(); times=[]; rows=[]
        for name,image,gt in dataset:
            result=detect_with_timing(image,args.threshold,model_id); people=[d for d in result['detections'] if d['label']=='person']
            tp,fp,fn=match(people,gt); counts.update({'tp':tp,'fp':fp,'fn':fn}); times.append(result['inference_seconds']*1000)
            rows.append({'image':name,'ground_truth_count':len(gt),'tp':tp,'fp':fp,'fn':fn,'latency_ms':round(times[-1],2)})
        tp,fp,fn=counts['tp'],counts['fp'],counts['fn']; precision=tp/(tp+fp) if tp+fp else 0.; recall=tp/(tp+fn) if tp+fn else 0.; f1=2*precision*recall/(precision+recall) if precision+recall else 0.
        out={'tp':tp,'fp':fp,'fn':fn,'precision':precision,'recall':recall,'f1':f1,'median_latency_ms':statistics.median(times),'images':rows}
        report['models'][model_id]=out; print(json.dumps({'model':model_id,**{k:v for k,v in out.items() if k!='images'}}),flush=True)
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2),encoding='utf-8'); print('Saved',out,flush=True)
if __name__=='__main__': main()
