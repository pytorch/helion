# Bit-identity of the int64-key top-k vs the int32 max+min form on random + tie-heavy inputs (torch emulation).
import torch
def old(v):
    v=v.clone(); idx=torch.arange(256,dtype=torch.int32); ids=[]
    for _ in range(8):
        b=v.max(); bid=torch.where(v==b, idx, 256).min(); v=torch.where(idx==bid, torch.tensor(-2147483648,dtype=torch.int32), v); ids.append(int(bid))
    return ids
def new(v):
    idx=torch.arange(256,dtype=torch.int32); k=v.to(torch.int64)*512+(511-idx).to(torch.int64); ids=[]
    for _ in range(8):
        bid=511-int(k.max() & 511); k=torch.where(idx==bid, torch.tensor(-9223372036854775807), k); ids.append(bid)
    return ids
g=torch.Generator().manual_seed(0); bad=0
for t in range(20000):
    if t%2: v=torch.randint(-5,5,(256,),generator=g,dtype=torch.int32)
    else: v=torch.randint(-2**31,2**31-1,(256,),generator=g,dtype=torch.int64).to(torch.int32)
    bad += old(v)!=new(v)
print("mismatches", bad)
