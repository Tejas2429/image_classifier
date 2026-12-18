import argparse, json
import torch
from PIL import Image
from project import make_model, transform

def predict(path, checkpoint, topk=3):
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=make_model(pretrained=False); model.load_state_dict(ck['state_dict']); model.eval()
    with Image.open(path) as image: x=transform(size=ck['image_size'])(image.convert('RGB')).unsqueeze(0)
    with torch.no_grad(): probs=model(x).softmax(1)[0]; values,indices=probs.topk(min(topk,len(ck['classes'])))
    return [{'class':ck['classes'][i], 'probability':round(float(v),4)} for v,i in zip(values,indices)]
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('image'); p.add_argument('--checkpoint',default='runs/default/best.pt'); p.add_argument('--topk',type=int,default=3); a=p.parse_args()
    print(json.dumps(predict(a.image,a.checkpoint,a.topk),indent=2))
