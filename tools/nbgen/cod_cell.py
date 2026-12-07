# ==============================================================================
# [COD] PHE + HƯỚNG (Camp–Orientation Decoding) — suy luận cấp CÂY HỘI THOẠI lúc dự đoán.
# Dùng lại checkpoint LRKF v1 tốt nhất (chọn trên dev), KHÔNG train lại.
# Nhãn dev chỉ dùng để CHỌN cấu hình; nhãn test chỉ dùng để ĐO. Không dùng nhãn nào làm đầu vào.
# Đầu vào dùng thêm so với LRKF v1: các nhánh khác của CÙNG cây hội thoại (cùng target) + mã người nói.
#
#  1. Neutral hay có lập trường: giữ nguyên theo LRKF v1 (argmax = Neutral -> Neutral).
#  2. Bằng chứng chiều của nút v: d_v = p_F − p_A (LRKF v1)  [+ μ·e_v từ NLI nếu cell NLI đã chạy].
#  3. Bằng chứng của người dùng u: h_u = Σ_{v do u viết} d_v  (nút gốc nhân ρ).
#  4. Chiều của người dùng t_u, 3 cách:
#       user : t_u = tanh(h_u)                                        (chỉ gộp các bài của cùng một người)
#       camp : phe s_u = dấu vector riêng lớn nhất của đồ thị trả lời có dấu (mỗi lần trả lời người khác = −1);
#              hướng của cây o = sign(Σ_u s_u·h_u);  t_u = o·s_u         (cấu trúc phe + 1 bit hướng / cây)
#       ising: trường trung bình  m_u = tanh(h_u + γ·Σ_b A_ub·m_b)     (bằng chứng và cấu trúc phe cùng lúc)
#  5. Chiều cuối của nút có lập trường: sign(d_v + κ·t_u).
#  Mọi siêu tham số (cách, κ, ρ, γ, μ) chọn trên DEV; có cả lựa chọn "base" (= LRKF v1 nguyên bản).
# ==============================================================================
import collections

LN = ['Favor', 'Against', 'Neutral']
KAPPAS = [0.5, 1.0, 2.0, 100.0]
RHOS = [1.0, 3.0]
GAMMAS = [0.25, 0.5, 1.0, 2.0]
MUS = [0.0, 0.5, 1.0, 2.0] if 'NLI_EVID' in globals() else [0.0]


def load_raw(mode):
    content = json.load(open(getattr(config, f'{mode}_path'), 'r', encoding='utf-8'))
    return content[:30] if config.debug else content


@torch.no_grad()
def node_probs(loader):
    trainer.model.eval()
    out = []
    for data in loader:
        _, logits = trainer.model(**data)
        out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def tree_graph(idx, info):
    """Đồ thị người dùng của 1 cây: A_ab = −(số lần a, b trả lời nhau). Phe = dấu vector riêng lớn nhất của A."""
    users = sorted({info[i][0] for i in idx} | {info[i][1] for i in idx if info[i][1] is not None})
    ix = {u: k for k, u in enumerate(users)}
    A = np.zeros((len(users), len(users)))
    for i in idx:
        u, pu, _ = info[i]
        if pu is not None and pu != u:
            A[ix[u], ix[pu]] -= 1
            A[ix[pu], ix[u]] -= 1
    s = np.zeros(len(users))
    if len(users) > 1 and np.abs(A).sum() > 0:
        _, V = np.linalg.eigh(A)
        v = V[:, -1]
        s = np.where(np.abs(v) < 1e-9, 0.0, np.sign(v))
    return users, ix, A, s


def build_split(mode, loader):
    raw = load_raw(mode)
    ids = [it['id'] for it in loader.dataset.data]
    assert ids == [x['id'] for x in raw], f'{mode}: thứ tự dữ liệu không khớp'
    info = [(x['speakers'][-1], x['speakers'][-2] if len(x['speakers']) > 1 else None, len(x['sentences']) == 1) for x in raw]
    T = collections.defaultdict(list)
    for i, x in enumerate(raw):
        T[x['target']].append(i)
    G = {t: tree_graph(idx, info) for t, idx in T.items()}
    E = np.asarray(NLI_EVID[mode]) if 'NLI_EVID' in globals() else np.zeros(len(raw))
    P = node_probs(loader)
    if 'tpn_normalize' in globals():   # [TPN] mô hình dự đoán trong không gian "lõi" -> đổi p_F <-> p_A cho target phủ định
        fl = np.array([tpn_normalize(x['target'])[1] for x in raw])
        P[fl] = P[fl][:, [1, 0, 2]]
    return dict(raw=raw, P=P, info=info, T=T, G=G, E=E,
                y=np.array([x['label'] for x in raw]), types=[x.get('target_type', 'n') for x in raw])


def user_dir(S, idx, d, method, rho, gamma):
    users, ix, A, s = S['G'][S['raw'][idx[0]]['target']]
    h = np.zeros(len(users))
    for i in idx:
        u, _, root = S['info'][i]
        h[ix[u]] += d[i] * (rho if root else 1.0)
    if method == 'user':
        return ix, np.tanh(h), None
    if method == 'camp':
        o = 1.0 if (s * h).sum() >= 0 else -1.0
        return ix, np.where(s != 0, o * s, np.tanh(h)), o
    m = np.tanh(h)
    for _ in range(60):
        m = 0.5 * m + 0.5 * np.tanh(h + gamma * (A @ m))
    return ix, m, None


def decode(S, method, kappa=1.0, rho=1.0, gamma=0.5, mu=0.0):
    P = S['P']
    pred = P.argmax(1).copy()
    if method == 'base':
        return pred
    d = P[:, 0] - P[:, 1] + mu * S['E']
    for t, idx in S['T'].items():
        ix, tu, _ = user_dir(S, idx, d, method, rho, gamma)
        for i in idx:
            if pred[i] != 2:
                pred[i] = 0 if d[i] + kappa * tu[ix[S['info'][i][0]]] >= 0 else 1
    return pred


def mf(y, p):
    return 100 * f1_score(y, p, labels=[0, 1, 2], average='macro', zero_division=0)


trainer.model.load_state_dict(torch.load(os.path.join(trainer.save_dir, 'best_model.pth'), map_location=config.device))
DEV = build_split('dev', trainer.devLoader)
TEST = build_split('test', trainer.testLoader)

cfgs = [('base', {})]
for mu in MUS:
    for k in KAPPAS:
        cfgs.append(('user', dict(kappa=k, mu=mu)))
    for r in RHOS:
        for k in KAPPAS:
            cfgs.append(('camp', dict(kappa=k, rho=r, mu=mu)))
        for g in GAMMAS:
            for k in (1.0, 100.0):
                cfgs.append(('ising', dict(kappa=k, rho=r, gamma=g, mu=mu)))

rows = []
for meth, kw in cfgs:
    rows.append((meth, kw, mf(DEV['y'], decode(DEV, meth, **kw)), mf(TEST['y'], decode(TEST, meth, **kw))))
best = max(rows, key=lambda r: r[2])          # hoà -> giữ cấu hình đứng trước (base đứng đầu)
fmt = lambda m, kw: m + ('' if not kw else ' ' + ' '.join(f'{k}={v}' for k, v in kw.items()))

print('\n' + '=' * 104)
print(f'[COD] {len(rows)} cấu hình. Tốt nhất theo DEV của từng nhóm (cột test chỉ để tham khảo):')
print(f"{'Cấu hình':<52} | {'Dev F1':>7} | {'Test F1':>7}")
print('-' * 74)
groups = collections.OrderedDict()
for r in rows:
    key = (r[0], r[1].get('mu', 0.0))
    if key not in groups or r[2] > groups[key][2]:
        groups[key] = r
for r in groups.values():
    print(f'{fmt(r[0], r[1]):<52} | {r[2]:7.2f} | {r[3]:7.2f}')
print('-' * 74)
print('10 cấu hình dev cao nhất:')
for r in sorted(rows, key=lambda r: -r[2])[:10]:
    print(f'  {fmt(r[0], r[1]):<50} | {r[2]:7.2f} | {r[3]:7.2f}')

meth, kw = best[0], best[1]
final = decode(TEST, meth, **kw)
base = decode(TEST, 'base')
y = TEST['y']
ch = final != base
helped, hurt = int(((final == y) & ch).sum()), int(((base == y) & ch).sum())
print(f'\n[COD] Chọn trên dev: {fmt(meth, kw)}')
print(f'[COD] So với nền (cùng checkpoint) trên test: đổi {int(ch.sum())} mẫu -> sửa đúng {helped}, làm sai {hurt}, '
      f'sai->sai {int(ch.sum()) - helped - hurt}')

print('\n' + '=' * 104)
print(f'KẾT QUẢ COD (báo cáo được; suy luận cấp cây) — {fmt(meth, kw)}')
for nm, p in (('COD', final), ('Nền', base)):
    g = f1_score(y, p, labels=[0, 1, 2], average=None, zero_division=0) * 100
    print(f'  {nm:<8}: ' + ' | '.join(f'{LN[c]} {g[c]:.2f}' for c in range(3))
          + f' | Macro-F1 {g.mean():.2f} | Accuracy {100 * (p == y).mean():.2f}')
print('=' * 104)
trainer.print_paper_comparison_table(y, final, TEST['types'], epoch_info='LRKF v1 + COD')

# ---------------- Chẩn đoán trên test (nhãn chỉ dùng để ĐO) ----------------
print('[COD] CHẨN ĐOÁN TRÊN TEST (nhãn chỉ để đo)')
pol = np.isin(y, [0, 1])
gdir = np.where(y == 0, 1, -1)
d_base = TEST['P'][:, 0] - TEST['P'][:, 1]
print(f'  Chiều F/A đúng trên {pol.sum()} nút có nhãn F/A: LRKF v1 {100 * (np.sign(d_base + 1e-12)[pol] == gdir[pol]).mean():.1f}%'
      + (f" | NLI một mình {100 * (np.sign(TEST['E'] + 1e-12)[pol] == gdir[pol]).mean():.1f}%" if 'NLI_EVID' in globals() else ''))
pm = np.isin(final, [0, 1]) & pol
pb = np.isin(base, [0, 1]) & pol
print(f'  Trên nút có nhãn F/A và được đoán F/A: chiều đúng LRKF v1 {100 * (base[pb] == y[pb]).mean():.1f}% ({pb.sum()}) '
      f'-> COD {100 * (final[pm] == y[pm]).mean():.1f}% ({pm.sum()})')
ok_struct = n_struct = ok_bit = n_tree = 0
mu_c, rho_c = kw.get('mu', 0.0), kw.get('rho', 1.0)
d_c = d_base + mu_c * TEST['E']
for t, idx in TEST['T'].items():
    users, ix, A, s = TEST['G'][t]
    vs = [i for i in idx if pol[i] and s[ix[TEST['info'][i][0]]] != 0]
    if not vs:
        continue
    agree = sum(1 for i in vs if s[ix[TEST['info'][i][0]]] == gdir[i])
    ok_struct += max(agree, len(vs) - agree); n_struct += len(vs)
    o_star = 1 if agree >= len(vs) - agree else -1
    _, _, o = user_dir(TEST, idx, d_c, 'camp', rho_c, 0.0)
    ok_bit += int(o == o_star); n_tree += 1
print(f'  Phe từ cấu trúc trả lời + hướng ORACLE mỗi cây (trần của cách camp): {100 * ok_struct / max(n_struct, 1):.1f}%')
print(f'  Bit hướng của cây (cách camp, μ={mu_c}, ρ={rho_c}) đúng ở {ok_bit}/{n_tree} cây')