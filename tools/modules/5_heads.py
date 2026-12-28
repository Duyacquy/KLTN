# -*- coding: utf-8 -*-
"""MỔ XẺ MODULE (4b): bật / tắt TỪNG module của LRKF và SITPCL trên CÙNG đặc trưng PLM đóng băng (4_feat.py) — so sánh có đối chứng, nhiều seed.
Các lớp viết lại theo lô, có kiểm tra khớp với class gốc trong notebook. Số epoch cố định, không chọn trên dev. Chỉ TRAIN + DEV.
Đặc trưng nén PCA còn 128 chiều cho vừa CPU (768 chiều: hơn 10 phút mỗi cấu hình). Đây là bản THAY THẾ rẻ (PLM không được tinh chỉnh) -> chỉ dùng để so module với nhau, không so với bảng chính.
  python -X utf8 tools/modules/5_heads.py zscsd|stance <thư mục đặc trưng> <seed> <cấu hình,...>   -> 1 dòng JSON mỗi cấu hình"""
import ast, collections, glob, json, os, re, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\', '/') + '/'; torch.set_num_threads(1); D = 128; EP, BS, LR = 6, 32, 1e-3

class LRKF(nn.Module):
    def __init__(s, drop=(), hops=3, nrel=4):
        super().__init__(); s.drop, s.hops, s.nrel = drop, hops, nrel
        s.c1, s.c2 = nn.Conv1d(D, D, 3, padding=1), nn.Conv1d(D, D, 3, padding=1); s.w0, s.w1 = nn.Linear(D, D), nn.Linear(D, D); s.rel = nn.ModuleList([nn.Linear(D, D) for _ in range(nrel)]); s.slf = nn.Linear(D, D)
        s.norm = nn.LayerNorm(D); s.proj = nn.ModuleList([nn.Linear(D, 1) for _ in range(3)]); s.out = nn.Sequential(nn.Dropout(.2), nn.Linear(3 * D, 3))
    def streams(s, H, r):                                             # H (B, n, D); r (B, n-1) loại quan hệ của cạnh i -> i+1
        B, n, _ = H.shape; a = s.c2(F.gelu(s.c1(H.transpose(1, 2)))).transpose(1, 2)
        if n == 1: return [a, H, H]
        A = torch.eye(n) + torch.diag(torch.ones(n - 1), 1) + torch.diag(torch.ones(n - 1), -1); d = A.sum(1) ** -.5; A = d[:, None] * A * d[None]; b = A @ s.w1(F.gelu(A @ s.w0(H))); o = s.slf(H)
        for q in range(s.nrel):
            m = (r == q).float(); M = torch.diag_embed(m, 1) + torch.diag_embed(m, -1); g = M.sum(2); o = o + s.rel[q](torch.where(g > 0, 1 / g.clamp(min=1), g)[..., None] * M @ H)
        return [a, b, F.gelu(o)]
    def fuse(s, X):
        out = []
        for k, h in enumerate(X):
            h = h[:, -1]                                              # chỉ cần lượt cuối: multi-hop không trộn lượt nào khác vào (1_func.py mục A)
            for _ in range(s.hops): h = h + .1 * s.norm(torch.sigmoid(s.proj[k](h * h)) * h)
            out.append(h * (0. if k in s.drop else 1.))
        return torch.cat(out, -1)
    def forward(s, H, r, sp): v = s.fuse(s.streams(H, r)); return s.out(v), None

class Att(nn.Module):
    def __init__(s): super().__init__(); s.query_proj, s.key_proj, s.value_proj = nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, D)
    def forward(s, q, K): return (torch.softmax((s.query_proj(q)[:, None] @ s.key_proj(K).transpose(1, 2)) * D ** -.5, -1) @ s.value_proj(K))[:, 0]
class SIT(nn.Module):
    def __init__(s, sse=True, gru=True):
        super().__init__(); s.sse, s.gru_ = sse, gru; s.gru = nn.GRU(D, D, 1, batch_first=True); s.fc = nn.Linear(D, 3); s.linear_intra, s.linear_inter = nn.Linear(2 * D, D), nn.Linear(D, D); s.attention_intra, s.attention_inter = Att(), Att()
    def sse_(s, U, sp):                                               # sp: mẫu người nói chung cho cả nhóm
        V, last = [], {}
        for i, u in enumerate(sp):
            if u not in last: V.append(U[:, i])
            else: p = last[u]; V.append(s.attention_intra(s.linear_intra(torch.cat([V[p], U[:, i]], -1)), U[:, :i + 1]) + s.attention_inter(s.linear_inter(U[:, i]), torch.stack(V[p:i], 1)))
            last[u] = i
        return torch.stack(V, 1)
    def forward(s, H, r, sp):
        o = s.gru(H)[0] if s.gru_ else H; v = s.sse_(o, sp) if s.sse else o; return s.fc(v[:, -1]), v
class Last(nn.Module):
    def __init__(s): super().__init__(); s.out = nn.Sequential(nn.Dropout(.2), nn.Linear(D, 3))
    def forward(s, H, r, sp): return s.out(H[:, -1]), None

def tpcl(v, t):                                                       # = target_CL: kéo mọi lượt cùng chủ đề về một nguyên mẫu
    u, k = torch.unique(t, return_inverse=True); P = torch.zeros(len(u), D).index_add(0, k, v) / torch.bincount(k)[:, None]; return F.cross_entropy(F.normalize(v, dim=-1) @ F.normalize(P, dim=-1).T / .1, k)
def wtc(v, t, y):                                                     # NGƯỢC với TPCL: chỉ so các bài TRONG cùng chủ đề, kéo cùng nhãn, đẩy khác nhãn
    z = F.normalize(v, dim=-1); S = z @ z.T / .1; e = torch.eye(len(v), dtype=torch.bool); same = (t[:, None] == t[None]) & ~e; pos = same & (y[:, None] == y[None]); ok = (pos.sum(1) > 0) & ((same & ~pos).sum(1) > 0)
    if not ok.any(): return v.sum() * 0
    lp = S - torch.logsumexp(S.masked_fill(~same, -1e9), 1, keepdim=True); return -((lp * pos).sum(1)[ok] / pos.sum(1)[ok]).mean()
CFG = {'chỉ lượt cuối (không ngữ cảnh)': (Last, 0, 0, 0), 'LRKF đủ': (LRKF, 0, 0, 0), 'LRKF bỏ LKL': (lambda: LRKF((0,)), 0, 0, 0), 'LRKF bỏ CRL': (lambda: LRKF((1,)), 0, 0, 0), 'LRKF bỏ LRL': (lambda: LRKF((2,)), 0, 0, 0), 'LRKF bỏ multi-hop': (lambda: LRKF((), 0), 0, 0, 0),
       'GRU': (lambda: SIT(False), 0, 0, 0), 'GRU+SSE': (SIT, 0, 0, 0), 'GRU+TPCL': (lambda: SIT(False), 1, 0, 0), 'SITPCL đủ (GRU+SSE+TPCL)': (SIT, 1, 0, 0), 'GRU+SSE, lô gom chủ đề (đối chứng)': (SIT, 0, 0, 1), 'GRU+SSE+so trong chủ đề (đảo TPCL)': (SIT, 0, 1, 1),
       'LRKF đủ, loss CHỈ hỏi có/không lập trường': (LRKF, 0, 0, 2), 'GRU+SSE, loss CHỈ hỏi có/không lập trường': (SIT, 0, 0, 2)}

def check():                                                          # khớp với class gốc
    src = lambda nb: re.sub(r'^\s*[!%].*$', '', '\n'.join(''.join(c['source']) for c in json.load(open(R + nb, encoding='utf-8'))['cells'] if c['cell_type'] == 'code'), flags=re.M)
    def take(c, n): return '\n'.join(ast.get_source_segment(c, x) for x in ast.parse(c).body if getattr(x, 'name', '') in n)
    g = dict(globals()); exec(take(src('notebooks/04_scd/scd-zscsd-seed1234.ipynb'), {'LocalKnowledgeLayer', 'GCNLayer', 'RGCNLayer', 'build_adjacency', 'build_relational_adjacency', 'MultiHopAttentionFusion'}), g); exec(take(src('notebooks/00_baselines/sitpcl-zscsd-seed42.ipynb'), {'map_sequence', 'Attention', 'SSE'}), g)
    H = torch.randn(1, 5, D); r = torch.tensor([[3, 0, 3, 1]]); m = LRKF().eval(); E = [(i, i + 1) for i in range(4)]; a, b, c, f = g['LocalKnowledgeLayer'](D), g['GCNLayer'](D), g['RGCNLayer'](D, 4), g['MultiHopAttentionFusion'](D, 3, .1)
    for x, w in ((a.conv1, m.c1), (a.conv2, m.c2), (b.w0, m.w0), (b.w1, m.w1), (c.w_self, m.slf), (f.norm, m.norm), *zip(c.w_rel, m.rel), *zip(f.proj, m.proj)): x.load_state_dict(w.state_dict())
    o = f(a(H[0]), b(H[0], g['build_adjacency'](5, E, 'cpu')), c(H[0], g['build_relational_adjacency'](5, E, r[0].tolist(), 4, 'cpu')), 4); assert torch.allclose(o, m.fuse(m.streams(H, r))[0], atol=1e-4), 'LRKF lệch'
    q = SIT(); s = g['SSE'](D); s.load_state_dict({k: v for k, v in q.state_dict().items() if k.split('.')[0].startswith(('linear', 'attention'))}); sp = list('abacb'); assert torch.allclose(s(H[0], sp), q.sse_(H, sp)[0], atol=1e-4), 'SSE lệch'

def main():
    ds, S, seed, names = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(',') if len(sys.argv) > 4 else list(CFG); names = [list(CFG)[int(n)] if n.isdigit() else n for n in names]; torch.manual_seed(0); check()
    fs = sorted(glob.glob(f'{S}/feat_{ds}_*.npy')); V = np.concatenate([np.load(f) for f in fs]); KEY = [tuple(k) for f in fs for k in json.load(open(f.replace('feat_', 'key_').replace('.npy', '.json'), encoding='utf-8'))]; ix = {k: i for i, k in enumerate(KEY)}; ttr = {k[0] for k in KEY}
    FN = {'zscsd': 'data/ZS-CSD/{}_data.json', 'stance': 'data/Stanceosaurus_reconstructed_dialogues/{}_conversations.json'}[ds]; NM = lambda x: tuple(map(str, x.get('raw_usernames') or x['speakers'])); T_ = {}
    nb = json.load(open(R + {'zscsd': 'notebooks/04_scd/scd-zscsd-seed1234.ipynb', 'stance': 'notebooks/04_scd/scd-stance-unified-seed42.ipynb'}[ds], encoding='utf-8')); co = re.sub(r'^\s*[!%].*$', '', '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'), flags=re.M); e = {'re': re}
    for q in ast.parse(co).body:
        if getattr(q, 'name', '') == 'classify_discourse_relation' or (isinstance(q, ast.Assign) and any(isinstance(z, ast.Name) and re.search('MARKERS|RELATION', z.id) for z in q.targets)): exec(ast.get_source_segment(co, q), e)
    def load(sp):
        X = [x for x in json.load(open(R + FN.format(sp), encoding='utf-8')) if x['target'] in ttr]; O = []
        for x in X:
            u = NM(x); m = {}; O.append(dict(i=[ix[(x['target'], a, str(b))] for a, b in zip(x['sentences'], x['speakers'])], r=[e['classify_discourse_relation'](a, b) for a, b in zip(x['sentences'], x['sentences'][1:])], sp=tuple(m.setdefault(a, len(m)) for a in u), y=int(x['label']), t=T_.setdefault(x['target'], len(T_))))
        return X, O
    _, tr = load('train'); Xd, dv = load('dev'); use = np.unique([i for o in tr for i in o['i']]); V = (V - V[use].mean(0)) / (V[use].std(0) + 1e-6); w_, Q_ = np.linalg.eigh(V[use].T @ V[use] / len(use)); print(f'# PCA {D} chiều giữ {100 * w_[-D:].sum() / w_.sum():.0f}% phương sai'); V = V @ Q_[:, -D:]; V = torch.tensor((V / V[use].std()).astype(np.float32)); Y = torch.tensor([o['y'] for o in tr]); TT = np.array([o['t'] for o in tr])
    y = np.array([o['y'] for o in dv]); t = np.array([o['t'] for o in dv]); fa = y < 2; node = {}
    for i, x in enumerate(Xd): node.setdefault((x['target'], tuple(x['sentences']), NM(x)), i)
    par = np.array([node.get((x['target'], tuple(x['sentences'][:-1]), NM(x)[:-1]), -1) if len(x['sentences']) > 1 else -1 for x in Xd]); oth = np.array([len(o['sp']) > 1 and o['sp'][-1] != o['sp'][-2] for o in dv]); c = np.flatnonzero((par >= 0) & oth); c = c[fa[c] & fa[par[c]]]
    prev = np.full(len(y), -1)
    for i, x in enumerate(Xd):
        u = NM(x); j = next((j for j in range(len(u) - 2, -1, -1) if u[j] == u[-1]), None)
        if j is not None: prev[i] = node.get((x['target'], tuple(x['sentences'][:j + 1]), u[:j + 1]), -1)
    q = np.flatnonzero(prev >= 0); q = q[fa[q] & fa[prev[q]]]; k_ = np.unique(t, return_inverse=True)[1]; cen = lambda v: v - (np.bincount(k_, v) / np.bincount(k_))[k_]
    def fwd(m, items):
        g = collections.defaultdict(list)
        for j, o in enumerate(items): g[o['sp']].append(j)
        L, W, Wt, od = [], [], [], []
        for sp, J in g.items():
            lg, v = m(V[torch.tensor([items[j]['i'] for j in J])], torch.tensor([items[j]['r'] for j in J]).reshape(len(J), -1), sp); L.append(lg); od += J
            if v is not None: W.append(v); Wt.append(torch.tensor([items[j]['t'] for j in J]))
        inv = torch.argsort(torch.tensor(od)); return torch.cat(L)[inv], (torch.cat([v.reshape(-1, D) for v in W]), torch.cat([a.repeat_interleave(v.shape[1]) for a, v in zip(Wt, W)]), torch.cat([v[:, -1] for v in W])[inv]) if W else None
    for nm in names:
        mk, a1, a2, grp = CFG[nm]; torch.manual_seed(seed); rng = np.random.default_rng(seed); m = mk(); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-2)
        for _ in range(EP):
            m.train(); P = rng.permutation(len(tr))
            if grp == 1:                                                   # lô = 4 khối, mỗi khối 8 bài cùng chủ đề
                P = P[np.argsort(TT[P], kind='stable')]; bl = [P[i:i + 8] for i in range(0, len(P), 8)]; P = np.concatenate([bl[i] for i in rng.permutation(len(bl))])
            for b in range(0, len(P), BS):
                j = P[b:b + BS]; lg, w = fwd(m, [tr[i] for i in j]); l = F.cross_entropy(lg, Y[j])
                if grp == 2: z = torch.log_softmax(lg, -1); l = -torch.where(Y[j] == 2, z[:, 2], torch.logsumexp(z[:, :2], 1)).mean()
                if a1: l = l + tpcl(w[0], w[1])
                if a2: l = l + .5 * wtc(w[2], torch.tensor(TT[j]), Y[j])
                opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
        m.eval()
        with torch.no_grad(): lg = torch.log_softmax(torch.cat([fwd(m, dv[i:i + 256])[0] for i in range(0, len(dv), 256)]), -1).numpy()
        p, d, n_ = lg.argmax(1), lg[:, 0] - lg[:, 1], np.exp(lg[:, 2]); K = np.zeros((3, 3)); np.add.at(K, (y, p), 1); sh = lambda v: 100 * (1 - cen(v).var() / v.var()); zz = lambda v: v - (np.bincount(t[c], v, minlength=t.max() + 1) / np.maximum(np.bincount(t[c], minlength=t.max() + 1), 1))[t[c]]
        print(json.dumps(dict(ds=ds, seed=seed, cfg=nm, f1=100 * (2 * np.diag(K) / np.maximum(K.sum(0) + K.sum(1), 1)).mean(), aucE=100 * roc_auc_score(fa, 1 - n_), aucO=100 * roc_auc_score(y[fa] == 0, d[fa]), aucOin=100 * roc_auc_score(y[fa] == 0, cen(d)[fa]), shO=sh(d), shN=sh(n_), self=100 * np.mean((d[q] > 0) != (d[prev[q]] > 0)), pc=100 * np.corrcoef(zz(d[c]), zz(d[par[c]]))[0, 1]), ensure_ascii=False), flush=True)
if __name__ == '__main__': main()
