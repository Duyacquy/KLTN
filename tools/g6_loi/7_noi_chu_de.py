# -*- coding: utf-8 -*-
"""Chủ đề dev có họ hàng trong train: (1) các mạng hiện tại có tận dụng được không? (2) học phe từ chủ đề họ hàng rồi chuyển sang thì được bao nhiêu?
Cặp họ hàng + dấu (+ cùng chiều, - ngược chiều) ở đây do LLM ghi TAY, chỉ để đo trần. Không đọc test."""
import sys, collections, numpy as np
sys.path.insert(0, 'tools/g5_pretest'); from chung import *
from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score
T, D = L.Split('zscsd', 'train'), L.Split('zscsd', 'dev'); g = np.random.default_rng(0)
HO = {'结婚不需要户口本只需要身份证': '+支持结婚不用征得父母同意', '特斯拉降价': '-特斯拉不好', '特斯拉汽车安全性': '-特斯拉不好', '梅西提前下场应赔偿违约金': '-梅西', '排斥同性恋': '+反对同性恋 -反对教师因同性恋身份被开除', '厌恶同性恋': '+反对同性恋 -反对教师因同性恋身份被开除',
 '反感苹果手机': '+国产手机', '反对带男童进女厕': '-妈妈带男童进女厕 +禁止男童进女厕', '支持公务员考试35岁限制': '+反对取消公务员考试35岁限制', '应保持对罪犯子女考公限制': '-应该消除对罪犯子女考公限制 -建议消除对罪犯子女考公的限制', '反对彩礼习俗': '+反对收彩礼', '排斥彩礼': '+反对收彩礼',
 '关停下架拍照搜题APP': '+“拍照搜题”作业app不好', '排斥打新冠疫苗': '+反对打新冠疫苗', '不愿意打新冠疫苗': '+反对打新冠疫苗', '互联网平台账号不应显示IP属地': '-微信公众平台即将展示用户IP属地', '超雄基因孩子应被打掉': '+超雄基因宝宝不应该生下来', '反对西安某高校设置禁酒令': '+酒局文化'}
td, tt = np.array([e['target'] for e in D.ex]), np.array([e['target'] for e in T.ex]); y, yt = np.array(D.y), np.array(T.y); C, Ct = y < 2, yt < 2
assert all(k in set(td) for k in HO) and all(x[1:] in set(tt) for v in HO.values() for x in v.split())
SY = {'học trò': [E[b] for b, E in vong1('zscsd', D)['mem']]}; SY.update(baseline('zscsd', D)); R = np.isin(td, list(HO))
print(f'{len(HO)}/45 chủ đề dev có họ hàng trong train ({100 * R.mean():.0f}% số bài)')
print('1) Đúng phía (%) của các mạng: chủ đề CÓ họ hàng / KHÔNG có | AUC phe trong từng chủ đề (TB)')
def auc(s, m):
    r = [roc_auc_score(y[h] == 0, s[h]) for u in dict.fromkeys(td[m]) for h in [np.flatnonzero((td == u) & C)] if len(set(y[h])) == 2]; return 100 * np.mean(r)
for n, P in SY.items():
    s = [np.log(p[:, 0] + 1e-9) - np.log(p[:, 1] + 1e-9) if p.min() >= 0 else p[:, 0] - p[:, 1] for p in P]; f = lambda m: 100 * np.mean([((q > 0) == (y == 0))[m & C].mean() for q in s]); f1 = lambda m: np.mean([macro(y[m], p.argmax(1)[m]) for p in P])
    print(f'   {n:12s} đúng phía {f(R):.1f} / {f(~R):.1f} | AUC {np.mean([auc(q, R) for q in s]):.1f} / {np.mean([auc(q, ~R) for q in s]):.1f} | Macro-F1 {f1(R):.1f} / {f1(~R):.1f}')
print('\n2) Học phe CHỈ từ chủ đề họ hàng (TF-IDF ký tự + hồi quy logistic) rồi áp sang chủ đề dev, dấu ghi tay')
txt = lambda S, k: ['\n'.join(e['sents'][-k:][::-1][:1]) if k == 1 else e['sents'][-1] + ' ▁ ' + (e['sents'][-2] if len(e['sents']) > 1 else '') for e in S.ex]
for k in (1, 2):
    xt, xd = txt(T, k), txt(D, k); V = TfidfVectorizer(analyzer='char', ngram_range=(1, 3), sublinear_tf=True, min_df=2).fit(xt); A, B = V.transform(xt), V.transform(xd); O = np.full(D.n, np.nan); r = []
    for u, v in HO.items():
        i = np.concatenate([np.flatnonzero((tt == x[1:]) & Ct) for x in v.split()]); sg = np.concatenate([np.full(((tt == x[1:]) & Ct).sum(), x[0] == '+') for x in v.split()]); z = (yt[i] == 0) == sg
        c = LogisticRegression(C=10, class_weight='balanced', max_iter=2000).fit(A[i], z); h = np.flatnonzero(td == u); O[h] = c.decision_function(B[h]); hc = h[C[h]]; r.append((u, roc_auc_score(y[hc] == 0, O[hc]), len(i)))
    print(f'   {"câu cuối" if k == 1 else "câu cuối + câu cha"}: AUC phe TB {100 * np.mean([a for _, a, _ in r]):.1f} | số chủ đề > 50: {sum(a > .5 for _, a, _ in r)}/{len(r)} |', ', '.join(f'{u[:8]} {100 * a:.0f}' for u, a, _ in r))
