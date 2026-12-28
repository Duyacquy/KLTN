# -*- coding: utf-8 -*-
"""MỔ XẺ MODULE (1): module CÓ THỂ nhìn thấy gì? Lấy đúng class trong notebook LRKF / SITPCL (không chép lại), trọng số ngẫu nhiên, đo bằng gradient.
Kết luận loại này đúng với MỌI bộ trọng số. Kèm thống kê train+dev: bao nhiêu mẫu rơi vào điểm mù. Không đọc test.
  python -X utf8 tools/modules/1_func.py          (khoảng 1 phút)"""
import ast, collections, json, os, re, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\', '/') + '/'
torch.manual_seed(0); D = 64
def src(nb): return '\n'.join(''.join(c['source']) for c in json.load(open(R + nb, encoding='utf-8'))['cells'] if c['cell_type'] == 'code')
def take(code, names):
    code = re.sub(r'^\s*[!%].*$', '', code, flags=re.M); t = ast.parse(code)
    return '\n'.join(ast.get_source_segment(code, n) for n in t.body if getattr(n, 'name', None) in names)
L, S = {}, {}
lr = src('notebooks/04_scd/scd-zscsd-seed1234.ipynb'); si = src('notebooks/00_baselines/sitpcl-zscsd-seed42.ipynb')
exec(take(lr, {'LocalKnowledgeLayer', 'GCNLayer', 'RGCNLayer', 'build_adjacency', 'build_relational_adjacency', 'MultiHopAttentionFusion'}), {**globals()}, L)
g = {**globals()}; exec(take(si, {'map_sequence', 'Attention', 'SSE'}), g); S = g
G = {**globals(), **L}; exec(take(lr, {'LocalKnowledgeLayer', 'GCNLayer', 'RGCNLayer', 'build_adjacency', 'build_relational_adjacency', 'MultiHopAttentionFusion'}), G)

def reach(f, n=8, k=20):
    """Độ nhạy của đầu ra (lượt cuối) với từng lượt: lùi 0, 1, 2, ... ; TB k lần khởi tạo; chuẩn hoá lùi 0 = 1."""
    out = np.zeros(n)
    for _ in range(k):
        H = torch.randn(n, D, requires_grad=True); o = f()(H); g_, = torch.autograd.grad((o * torch.randn_like(o)).sum(), H); out += g_.norm(dim=1).detach().numpy()[::-1]
    return out / out[0]
ed = lambda n: [(i - 1, i) for i in range(1, n)]
def lkl(): m = G['LocalKnowledgeLayer'](D); return lambda H: m(H)[-1]
def crl(): m = G['GCNLayer'](D); return lambda H: m(H, G['build_adjacency'](len(H), ed(len(H)), 'cpu'))[-1]
def lrl(): m = G['RGCNLayer'](D, 4); return lambda H: m(H, G['build_relational_adjacency'](len(H), ed(len(H)), [3] * (len(H) - 1), 4, 'cpu'))[-1]
def fus(): m = G['MultiHopAttentionFusion'](D, 3, .1); return lambda H: m(H, H * 1, H * 1, len(H) - 1)
def gru(): m = nn.GRU(D, D, 1, batch_first=True); return lambda H: m(H[None])[0][0, -1]
def sse(sp):
    def f(): m = S['SSE'](D); return lambda H: m(H, sp)[-1]
    return f
print('A. ĐẦU RA CỦA LƯỢT CUỐI PHỤ THUỘC LƯỢT NÀO? (độ nhạy, lùi 0 = chính nó, lùi 1 = cha, ...; 0.00 = hoàn toàn không thấy)')
print(f'{"":44}' + ''.join(f'lùi {i:<3}' for i in range(8)))
for nm, f in [('LRKF  LKL (CNN)', lkl), ('LRKF  CRL (GCN)', crl), ('LRKF  LRL (R-GCN)', lrl), ('LRKF  multi-hop attention (gộp)', fus), ('SITPCL GRU', gru),
              ('SITPCL SSE, người nói lần ĐẦU', sse(list('abcdefgh'))), ('SITPCL SSE, đã nói ở lùi 2', sse(list('abcdefaf')[:6] + ['a', 'f'])), ]:
    print(f'  {nm:42}' + ''.join(f'{v:<7.2f}' if v > 0 else '0      ' for v in reach(f)))
n = 5; H = torch.randn(n, D)
A = G['build_adjacency'](n, ed(n), 'cpu'); print('\nB. CRL: trọng số khi trộn ở mỗi lớp (hàng của lượt cuối, từ cha tới chính nó):', np.round(A[-1, -2:].numpy(), 2), '-> luôn DƯƠNG, không có dấu; ma trận đối xứng:', bool(torch.allclose(A, A.T)))
m = G['RGCNLayer'](D, 4); a, b = [m(H, G['build_relational_adjacency'](n, ed(n), r, 4, 'cpu'))[-1] for r in ([3] * 4, [3] * 4)]
print('   CRL/LRL không nhận tên người nói làm đầu vào:', 'speaker' not in take(lr, {'GCNLayer', 'RGCNLayer', 'build_adjacency', 'build_relational_adjacency', 'LocalKnowledgeLayer', 'MultiHopAttentionFusion'}))
C = {}
CON = {'zscsd': ('data/ZS-CSD/{}_data.json',), 'stance': ('data/Stanceosaurus_reconstructed_dialogues/{}_conversations.json',)}
print('\nC. BAO NHIÊU MẪU RƠI VÀO ĐIỂM MÙ (dev)                                         ZS     Stance')
ns = {}; rel_zh = lr[lr.find('CONTRASTIVE_MARKERS'):]; st = src('notebooks/04_scd/scd-stance-unified-seed42.ipynb')
def relf(code):
    t = ast.parse(re.sub(r'^\s*[!%].*$', '', code, flags=re.M)); seg = []
    for q in t.body:
        if isinstance(q, ast.Assign) and any(isinstance(z, ast.Name) and re.search('MARKERS|RELATION', z.id) for z in q.targets): seg.append(ast.get_source_segment(re.sub(r'^\s*[!%].*$', '', code, flags=re.M), q))
        if getattr(q, 'name', '') == 'classify_discourse_relation': seg.append(ast.get_source_segment(re.sub(r'^\s*[!%].*$', '', code, flags=re.M), q))
    e = {'re': re}; exec('\n'.join(seg), e); return e
rows = collections.defaultdict(list)
for ds, code in (('zscsd', lr), ('stance', st)):
    e = relf(code); fn, ids = e['classify_discourse_relation'], e['RELATION_TO_ID']; X = json.load(open(R + CON[ds][0].format('dev'), encoding='utf-8')); N = len(X); nm = lambda x: list(map(str, x.get('raw_usernames') or x['speakers']))
    rows['bài gốc (không có ngữ cảnh -> đồ thị không làm gì)'].append(100 * np.mean([len(x['sentences']) == 1 for x in X]))
    rows['LRKF: có lượt nằm ngoài tầm 2 bước'].append(100 * np.mean([len(x['sentences']) > 3 for x in X]))
    ed_ = [fn(x['sentences'][-2], x['sentences'][-1]) for x in X if len(x['sentences']) > 1]
    rows['LRKF LRL: cạnh cha-con rơi vào loại mặc định "tóm tắt"'].append(100 * np.mean([r == ids['summary'] for r in ed_]))
    rows['SITPCL SSE: người viết CHƯA nói lần nào trước đó -> SSE bỏ qua'].append(100 * np.mean([nm(x)[-1] not in nm(x)[:-1] for x in X]))
    rows['   trong các bài trả lời'].append(100 * np.mean([nm(x)[-1] not in nm(x)[:-1] for x in X if len(x['sentences']) > 1]))
    # quan hệ logic theo luật có cho biết đồng tình / phản đối không?
    lab = {}
    for x in X: lab[(x['target'], tuple(x['sentences']))] = int(x['label'])
    P = [(fn(x['sentences'][-2], x['sentences'][-1]), int(x['label']), lab.get((x['target'], tuple(x['sentences'][:-1])))) for x in X if len(x['sentences']) > 1 and nm(x)[-1] != nm(x)[-2]]
    P = [(r, a != b) for r, a, b in P if a < 2 and b is not None and b < 2]; inv = {v: k for k, v in ids.items()}
    C[ds] = (len(P), 100 * np.mean([o for _, o in P]), {inv[r]: (sum(q == r for q, _ in P), round(100 * np.mean([o for q, o in P if q == r]), 1)) for r in ids.values() if any(q == r for q, _ in P)})
for k, v in rows.items(): print(f'  {k:72}' + ''.join(f'{z:7.1f}%' for z in v))
print('\nD. LOẠI QUAN HỆ LOGIC (luật từ nối) CÓ NÓI LÊN ĐỒNG TÌNH / PHẢN ĐỐI KHÔNG? dev, cặp trả lời người khác, cả hai có lập trường (số cặp, % khác phe thật)')
for ds, v in C.items(): print(f'  {ds}: chung {v[0]} cặp, {v[1]:.1f}% khác phe |', v[2])
