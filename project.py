"""CIFAR-10 transfer learning, evaluation, and embedding export."""
import argparse, csv, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

def transform(train=False, size=64):
    ops = [transforms.Resize((size, size))]
    if train: ops += [transforms.RandomHorizontalFlip()]
    return transforms.Compose(ops + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

def make_model(pretrained=True, finetune=False):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    net = models.resnet18(weights=weights)
    for param in net.parameters(): param.requires_grad = finetune
    net.fc = nn.Linear(net.fc.in_features, len(CLASSES))
    return net

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def limited(indices, labels, size, seed):
    if size is None or size >= len(indices): return np.asarray(indices)
    if size < len(CLASSES): raise ValueError("Subset size must be at least 10")
    selected, _ = train_test_split(indices, train_size=size, random_state=seed, stratify=np.asarray(labels)[indices])
    return selected

class HFDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, preprocessing=None):
        self.dataset = dataset
        self.targets = dataset['label']
        self.preprocessing = preprocessing
    def __len__(self): return len(self.dataset)
    def __getitem__(self, index):
        row=self.dataset[int(index)]
        image=row['img'].convert('RGB')
        return (self.preprocessing(image) if self.preprocessing else image), row['label']

def loaders(args):
    if args.huggingface:
        from datasets import load_dataset
        data=load_dataset('uoft-cs/cifar10')
        base=HFDataset(data['train'])
    else:
        base = datasets.CIFAR10(args.data, train=True, download=True)
    labels = np.asarray(base.targets)
    tr, val = train_test_split(np.arange(len(labels)), test_size=args.val_fraction, random_state=args.seed, stratify=labels)
    tr = limited(tr, labels, args.train_limit, args.seed)
    val = limited(val, labels, args.val_limit, args.seed)
    if args.huggingface:
        train_ds=HFDataset(data['train'], transform(True,args.image_size))
        eval_ds=HFDataset(data['train'], transform(False,args.image_size))
        test_ds=HFDataset(data['test'], transform(False,args.image_size))
    else:
        train_ds = datasets.CIFAR10(args.data, train=True, transform=transform(True, args.image_size))
        eval_ds = datasets.CIFAR10(args.data, train=True, transform=transform(False, args.image_size))
        test_ds = datasets.CIFAR10(args.data, train=False, download=True, transform=transform(False, args.image_size))
    ti = limited(np.arange(len(test_ds)), test_ds.targets, args.test_limit, args.seed)
    def loader(ds, idx, shuffle=False):
        return DataLoader(Subset(ds, idx), batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers)
    return loader(train_ds, tr, True), loader(eval_ds, tr), loader(eval_ds, val), loader(test_ds, ti), (tr, val, ti)

def evaluate(net, loader, device, features=False):
    net.eval(); ys=[]; preds=[]; embeddings=[]; total_loss=0
    with torch.no_grad():
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            if features:
                z=net.avgpool(net.layer4(net.layer3(net.layer2(net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))))))))
                z=torch.flatten(z,1); logits=net.fc(z); embeddings.append(z.cpu().numpy())
            else: logits=net(x)
            total_loss += nn.functional.cross_entropy(logits,y,reduction='sum').item()
            ys.extend(y.cpu().tolist()); preds.extend(logits.argmax(1).cpu().tolist())
    return {'loss':total_loss/len(ys), 'accuracy':accuracy_score(ys,preds)}, ys, preds, embeddings

def diagnosis(history):
    best=min(history, key=lambda x:x['val_loss']); gap=best['train_accuracy']-best['val_accuracy']
    if best['train_accuracy'] < .60 and best['val_accuracy'] < .60: label='possible underfitting'
    elif gap > .15: label='possible overfitting'
    else: label='no strong fit issue detected by these thresholds'
    return {'assessment':label, 'best_epoch':best['epoch'], 'train_validation_accuracy_gap':round(gap,4), 'caveat':'Heuristic only: inspect curves, data size and task baseline; 0.60 accuracy and 0.15 gap are illustrative heuristics, not universal rules.'}

def train(args):
    seed_everything(args.seed); torch.set_num_threads(args.threads)
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    train_loader, train_eval, val_loader, test_loader, indices=loaders(args)
    np.savez_compressed(out/'split_indices.npz', train=indices[0], validation=indices[1], test=indices[2])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net=make_model(not args.no_pretrained,args.finetune).to(device)
    optimizer=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=args.lr,weight_decay=args.weight_decay)
    best=float('inf'); stale=0; history=[]
    for epoch in range(1,args.epochs+1):
        net.train()
        if not args.finetune: # Keep frozen BatchNorm statistics fixed.
            net.eval(); net.fc.train()
        for x,y in train_loader:
            x,y=x.to(device),y.to(device); optimizer.zero_grad(); loss=nn.functional.cross_entropy(net(x),y); loss.backward(); optimizer.step()
        tr,_,_,_=evaluate(net,train_eval,device); val,_,_,_=evaluate(net,val_loader,device)
        row={'epoch':epoch,'train_loss':tr['loss'],'train_accuracy':tr['accuracy'],'val_loss':val['loss'],'val_accuracy':val['accuracy']}; history.append(row)
        print(json.dumps(row),flush=True)
        if val['loss'] < best:
            best=val['loss']; stale=0
            torch.save({'state_dict':net.state_dict(),'classes':CLASSES,'image_size':args.image_size,'pretrained':not args.no_pretrained,'finetune':args.finetune},out/'best.pt')
        else:
            stale+=1
            if stale>=args.patience: print('Early stopping'); break
    with (out/'history.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=history[0].keys()); w.writeheader(); w.writerows(history)
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for a,metric in zip(ax,['loss','accuracy']):
        for split in ['train','val']: a.plot([h['epoch'] for h in history],[h[split+'_'+metric] for h in history],label=split)
        a.set(title=metric,xlabel='Epoch'); a.legend()
    fig.tight_layout(); fig.savefig(out/'learning_curves.png'); plt.close(fig)
    checkpoint=torch.load(out/'best.pt',map_location=device,weights_only=True); net.load_state_dict(checkpoint['state_dict'])
    metrics,y,pred,emb=evaluate(net,test_loader,device,True)
    np.savez_compressed(out/'test_embeddings.npz',features=np.concatenate(emb),labels=np.array(y),predictions=np.array(pred))
    report=classification_report(y,pred,labels=list(range(10)),target_names=CLASSES,output_dict=True,zero_division=0)
    result={'config':vars(args),'device':str(device),'sizes':{'train':len(indices[0]),'validation':len(indices[1]),'test':len(indices[2])},'fit_diagnosis':diagnosis(history),'test':metrics,'classification_report':report,'confusion_matrix':confusion_matrix(y,pred,labels=list(range(10))).tolist()}
    (out/'report.json').write_text(json.dumps(result,indent=2)); print(json.dumps({'sizes':result['sizes'],'fit_diagnosis':result['fit_diagnosis'],'test':metrics,'macro_f1':report['macro avg']['f1-score']},indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data'); p.add_argument('--output',default='runs/default')
    p.add_argument('--epochs',type=int,default=10); p.add_argument('--patience',type=int,default=3)
    p.add_argument('--batch-size',type=int,default=64); p.add_argument('--image-size',type=int,default=64)
    p.add_argument('--lr',type=float,default=.001); p.add_argument('--weight-decay',type=float,default=.01)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--val-fraction',type=float,default=.1)
    p.add_argument('--train-limit',type=int); p.add_argument('--val-limit',type=int); p.add_argument('--test-limit',type=int)
    p.add_argument('--workers',type=int,default=0); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--huggingface',action='store_true',help='Use the Hugging Face CIFAR-10 mirror (requires datasets)'); p.add_argument('--finetune',action='store_true'); p.add_argument('--no-pretrained',action='store_true')
    args=p.parse_args()
    if args.epochs<1 or args.patience<1 or args.batch_size<1 or args.image_size<32 or not 0<args.val_fraction<1: p.error('Invalid training arguments')
    train(args)
if __name__=='__main__': main()
