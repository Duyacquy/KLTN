# -*- coding: utf-8 -*-
"""BẬC THANG — DỮ LIỆU VÀ CHI PHÍ: mỗi kiểu đọc phải mã hoá bao nhiêu token mỗi epoch; loss quan hệ có bao nhiêu nhãn ở mỗi phần. Chỉ TRAIN (+ đếm dev).
  HF_HUB_OFFLINE=1 python -X utf8 tools/ladder_pretest/2_cost.py zscsd|stance"""
import collections, json, os, sys, numpy as np
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\', '/') + '/'; sys.path[:0] = [R + 'tools/nbgen']; ds = sys.argv[1]
import m4_data as M
from transformers import AutoTokenizer
F = {'zscsd': 'data/ZS-CSD/train_data.json', 'stance': 'data/Stanceosaurus_reconstructed_dialogues/train_conversations.json'}[ds]; raw = json.load(open(R + F, encoding='utf-8')); tr = M.pick_phrasing(M.load_split(ds, 'train')); fo = M.make_folds(tr); X = [raw[e['idx']] for e in tr]
NM = lambda x: tuple(map(str, x.get('raw_usernames') or x['speakers'])); B, ML = {'zscsd': ('hfl/chinese-roberta-wwm-ext', 256), 'stance': ('vinai/bertweet-base', 128)}[ds]; tk = AutoTokenizer.from_pretrained(B, **({} if ds == 'zscsd' else {'use_fast': False})); C = {}
def n(s):
    if s not in C: C[s] = len(tk.tokenize(s))
    return C[s]
lab = {}
for x in X: lab.setdefault((x['target'], tuple(x['sentences'])), int(x['label']))
sep = [min(ML, n(x['target']) + n(x['sentences'][-1]) + 6) for x in X]
allp = {(x['target'], tuple(x['sentences'][:j])) for x in X for j in range(1, len(x['sentences']) + 1)}; pre = {(t, c[:j]) for t, c in allp for j in range(1, len(c))}; leaf = [(t, c) for t, c in allp if (t, c) not in pre]
ch = [min(ML, n(t) + n(s) + 6) for t, c in leaf for s in c]; jo = [min(ML, n(x['target']) + n(x['sentences'][-1]) + (n(x['sentences'][-2]) if len(x['sentences']) > 1 else 0) + min(100 if ds == 'zscsd' else 60, sum(n(s) for s in x['sentences'][:-2])) + 12) for x in X]
g_ = {}; [g_.setdefault((tuple(x['sentences']), int(int(x['label']) != 2)), x) for x in raw]; Z = list(g_.values()); lens = lambda x: [n(s) for s in x['sentences']]; T_ = lambda x: n(x['target'])
tp = sum(min(ML, T_(x) + sum(lens(x)[-2:]) + 10) for x in Z); ca = sum(min(ML, T_(x) + sum(lens(x)[-2:]) + min(100 if ds == 'zscsd' else 60, sum(lens(x)[:-2])) + 12) for x in Z); kc = {}
for x in Z:
    for j in range(1, len(x['sentences']) + 1): kc[(x['target'], tuple(x['sentences'][:j]))] = 1
pr = {(t, c[:j]) for t, c in kc for j in range(1, len(c))}; cc = sum(min(ML, n(t) + (n(c[i - 1]) if i else 0) + n(c[i]) + 10) for t, c in kc if (t, c) not in pr for i in range(len(c)))
EM = {'zscsd': (4, 6), 'stance': (8, 8)}[ds]; old = (tp + ca + cc) * 3 * EM[0]; A, B_ = 3 * sum(ch) * .8 * 5 * EM[1], (sum(ch) + 2 * sum(jo)) * .8 * 5 * EM[1]
CP = (f'  chi phí huấn luyện (triệu token): notebook M1 v2 đã chạy {old / 1e6:.0f} | bậc thang: notebook A (N0, N1) {A / 1e6:.0f} = {A / old:.1f} lần, notebook B (N2, N3) {B_ / 1e6:.0f} = {B_ / old:.1f} lần   (giả định dừng ở khoảng {EM[1]} epoch)')
P = [(e['target'], int(a != b)) for e, x in zip(tr, X) if len(x['sentences']) > 1 and NM(x)[-1] != NM(x)[-2] for a, b in [(int(x['label']), lab.get((x['target'], tuple(x['sentences'][:-1]))))] if b is not None and a < 2 and b < 2]
print(f'\n### {ds}: {len(X)} bài train sau khi mỗi nhóm giữ 1 cách phát biểu, {len({e["target"] for e in tr})} chủ đề | có lập trường {100 * np.mean([int(x["label"]) < 2 for x in X]):.0f}% | bị cắt vì quá {ML} token khi đọc chung: {100 * np.mean([j >= ML for j in jo]):.0f}%')
print(f'  đọc RIÊNG + trộn theo chuỗi: {len(leaf)} chuỗi lá, {len(ch)} lượt/epoch, {sum(ch) / 1e3:.0f} nghìn token  |  đọc CHUNG: {len(jo)} bài/epoch, {sum(jo) / 1e3:.0f} nghìn token')
c = collections.Counter(fo[t] for t, _ in P); print(f'  cặp có nhãn quan hệ (hai người khác nhau): {len(P)} ({100 * np.mean([o for _, o in P]):.0f}% khác phe) = {100 * len(P) / len(X):.0f}% số bài; theo 5 phần: {[c[k] for k in range(5)]}')
sp = [e for e, x in zip(tr, X) if NM(x)[-1] in NM(x)[:-1]]; print(f'  bài mà người viết đã nói trước đó trên cùng nhánh: {100 * len(sp) / len(X):.0f}% | số bài mỗi phần: {[sum(fo[e["target"]] == k for e in tr) for k in range(5)]}')
print(CP)
