# -*- coding: utf-8 -*-
"""MỔ XẺ MODULE (4a): đặc trưng [MASK] của PLM gốc (đóng băng) cho từng lượt, đúng khuôn prompt của LRKF / SITPCL. Chỉ TRAIN + DEV.
  HF_HUB_OFFLINE=1 python -X utf8 tools/modules/4_feat.py zscsd|stance <phần> <số phần> <thư mục tạm> [số chủ đề train]"""
import json, os, sys, numpy as np, torch
from transformers import AutoModel, AutoTokenizer
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\', '/') + '/'; ds, k, n, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; NT = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 6; torch.set_num_threads(2)
F = {'zscsd': 'data/ZS-CSD/{}_data.json', 'stance': 'data/Stanceosaurus_reconstructed_dialogues/{}_conversations.json'}[ds]; B = {'zscsd': 'hfl/chinese-roberta-wwm-ext', 'stance': 'vinai/bertweet-base'}[ds]
K = []
for sp in ('train', 'dev'):
    X = json.load(open(R + F.format(sp), encoding='utf-8')); T = sorted({x['target'] for x in X})
    if sp == 'train': T = [T[i] for i in np.random.default_rng(0).permutation(len(T))[:NT]]
    T = set(T); K += [(x['target'], a, str(b)) for x in X if x['target'] in T for a, b in zip(x['sentences'], x['speakers'])]
K = sorted(set(K)); K = K[k::n]; tk = AutoTokenizer.from_pretrained(B, **({} if ds == 'zscsd' else {'use_fast': False})); m = AutoModel.from_pretrained(B).eval(); ML = 128
def ids(t, s, u):
    if ds == 'zscsd':
        a, b, c = tk.tokenize('在话语“'), tk.tokenize(f'”中，用户{u}对'), tk.tokenize('的立场为'); T = tk.tokenize(t)[:40]; w = tk.tokenize(s)[:ML - len(a + b + c + T) - 5]
        z = ['[CLS]'] + a + w + b + ['[SEP]'] + T + ['[SEP]'] + c + ['[MASK]', '[SEP]']
    else:
        a, b, c = tk.tokenize('In the utterance "'), tk.tokenize(f'" , the stance of user {u} towards'), tk.tokenize('is'); T = tk.tokenize(t)[:48]; w = tk.tokenize(s)[:ML - len(a + b + c + T) - 5]
        z = ['<s>'] + a + w + b + ['</s>'] + T + ['</s>'] + c + ['<mask>', '</s>']
    return tk.convert_tokens_to_ids(z)
I = [ids(*q) for q in K]; o = np.argsort([len(q) for q in I]); V = np.zeros((len(I), 768), np.float32)
with torch.inference_mode():
    for b in range(0, len(o), 32):
        j = o[b:b + 32]; L = max(len(I[i]) for i in j); x = torch.tensor([I[i] + [tk.pad_token_id] * (L - len(I[i])) for i in j]); a = torch.tensor([[1] * len(I[i]) + [0] * (L - len(I[i])) for i in j])
        V[j] = m(input_ids=x, attention_mask=a).last_hidden_state[torch.arange(len(j)), torch.tensor([len(I[i]) - 2 for i in j])].numpy()
np.save(f'{out}/feat_{ds}_{k}.npy', V); json.dump(K, open(f'{out}/key_{ds}_{k}.json', 'w', encoding='utf-8'), ensure_ascii=False); print(ds, k, len(K))
