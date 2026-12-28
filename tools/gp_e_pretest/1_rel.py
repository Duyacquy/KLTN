# -*- coding: utf-8 -*-
"""PLM gốc đoán lại chủ đề từ bình luận. Tham số: <dataset> <phần> <số phần> <thư mục tạm>; HF_HUB_OFFLINE=1; 4 phần khoảng 4 phút -> results/gp_dump/rel_dev_*.json — chỉ TRAIN + DEV. Diễn giải: docs/KET_QUA_E.txt."""
import os; ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\','/')
# r(bài) = PLM gốc đoán lại được chủ đề (che hết) từ bình luận tới mức nào. 1 lượt / bài.
import sys,json,time,numpy as np,torch; sys.path[:0]=[ROOT+'/tools/nbgen']; import m4_data as M
from transformers import AutoTokenizer,AutoModelForMaskedLM
ds,sh,ns,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; torch.set_num_threads(2); zh=ds=='zscsd'
n=M.CFG_ALL[ds]['model']; tk=AutoTokenizer.from_pretrained(n); m=AutoModelForMaskedLM.from_pretrained(n).eval(); D=M.load_split(ds,'dev'); T={}
def tt(t): 
    if t not in T: T[t]=tk(t[:24] if zh else ' '.join(t.split()[:16]),add_special_tokens=False)['input_ids'][:24]
    return T[t]
def text(e):
    K=' '.join([tk.mask_token]*len(tt(e['target'])))
    return (f"话题：{K}。评论：{e['child'][:70]}" if zh else f"Topic : {K} . Comment : {' '.join(e['child'].split()[:36])}")
ix=sorted(range(len(D)),key=lambda i:len(text(D[i])))[sh::ns]; r=np.zeros(len(ix)); t0=time.time()
with torch.inference_mode():
    for b in range(0,len(ix),16):
        q=ix[b:b+16]; en=tk([text(D[i]) for i in q],padding=True,truncation=True,max_length=120,return_tensors='pt'); h=m.base_model(**en)[0]
        for j,i in enumerate(q):
            p=(en['input_ids'][j]==tk.mask_token_id).nonzero()[:,0]; ids=torch.tensor(tt(D[i]['target'])[:len(p)]); lp=(m.cls if hasattr(m,'cls') else m.lm_head)(h[j,p][None])[0].log_softmax(-1); r[b+j]=lp[range(len(ids)),ids].mean().item()
np.savez(f'{out}/rel_{ds}_{sh}.npz',ix=ix,r=r); print(ds,sh,len(ix),f'{time.time()-t0:.0f}s')
