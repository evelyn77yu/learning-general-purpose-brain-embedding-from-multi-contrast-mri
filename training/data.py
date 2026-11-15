"""Variable-modality input and case-level aggregation for matched S2/S4 runs.

Each real modality is encoded once. Padding never reaches the encoder and never
enters the modality mean. A T1-only case still has two independent augmentations.
"""
import torch
from torch.utils.data import Dataset

class Cases(Dataset):
    def __init__(self, rows): self.rows=rows
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; d=torch.load(r['cache'],map_location='cpu',weights_only=True)
        x=d['image']
        if 'cache_modality_indices' in r:x=x[r['cache_modality_indices']]
        assert x.ndim==5 and x.shape[1:]==(1,256,256,64)
        assert 1<=len(x)<=3 and len(x)==len(r['modalities'])
        return x,r['id']

def collate(items):
    maximum=max(len(x) for x,_ in items)
    x=torch.zeros((len(items),maximum,*items[0][0].shape[1:]),dtype=items[0][0].dtype)
    mask=torch.zeros((len(items),maximum),dtype=torch.bool)
    for i,(a,_) in enumerate(items):x[i,:len(a)]=a;mask[i,:len(a)]=True
    return x,mask,[r[1] for r in items]

def forward(vision,head,x,mask):
    assert mask.shape==x.shape[:2] and mask.any(1).all()
    features=vision(x[mask])[0].mean(1)
    case_index=torch.arange(len(x),device=x.device)[:,None].expand_as(mask)[mask]
    sums=torch.zeros((len(x),features.shape[-1]),device=features.device,dtype=features.dtype)
    sums=sums.index_add(0,case_index,features)
    pooled=sums/mask.sum(1,keepdim=True).to(features.dtype)
    return head(pooled)

def batch_indices(n,step,seed=20261015,batch=4):
    assert n%batch==0
    epoch,offset=divmod(step,n//batch)
    g=torch.Generator().manual_seed(seed+epoch)
    return torch.randperm(n,generator=g).tolist()[offset*batch:(offset+1)*batch]
