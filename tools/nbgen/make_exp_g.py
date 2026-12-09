"""Thí nghiệm G: Selective History Layer (SHL) — lượt cuối lấy thông tin từ TẤT CẢ lượt trước, có chọn lọc.
Tạo: rkf-stance-G-paper-shl (C + SHL), rkf-zscsd-C-paperlayers (C trên ZS-CSD), rkf-zscsd-G-paper-shl (C + SHL trên ZS-CSD)."""
import json, copy, os

HERE = os.path.dirname(os.path.abspath(__file__))
g = {'__name__': 'lib'}
exec(open(os.path.join(HERE, 'make_exp_de.py'), encoding='utf-8').read().split("if __name__ != '__main__'")[0], g)
get, put, rep, apply_C, apply_extra_frame, base_stance, REF_ROWS = (g[k] for k in ('get', 'put', 'rep', 'apply_C', 'apply_extra_frame', 'base', 'REF_ROWS'))

SHL_SRC = r'''def sparsemax(z):
    """Sparsemax (Martins & Astudillo, 2016) trên vector 1 chiều: giống softmax nhưng cho phép trọng số = 0 tuyệt đối."""
    zs, _ = torch.sort(z, descending=True)
    k = torch.arange(1, z.numel() + 1, device=z.device, dtype=z.dtype)
    cs = zs.cumsum(0) - 1
    k_z = (k * zs > cs).sum()
    tau = cs[k_z - 1] / k_z.to(z.dtype)
    return torch.clamp(z - tau, min=0)

class SelectiveHistoryLayer(nn.Module):
    """[SHL] Lượt cuối lấy thông tin từ TẤT CẢ các lượt trước, không giả định lượt i chỉ trả lời lượt i-1.
    1) Chấm điểm liên quan cho từng lượt trước j từ: nội dung (h_n, h_j, h_n⊙h_j, |h_n−h_j|), khoảng cách n−j,
       quan hệ người nói (cùng người với lượt cuối / người ở lượt ngay trước / người khác) và cờ lượt gốc.
    2) Sparsemax trên điểm + một ô "không chọn ai" (null): lượt nhiễu nhận trọng số đúng bằng 0;
       nếu không lượt nào đáng tin, trọng số dồn vào null và lượt cuối giữ nguyên.
    3) Mỗi lượt được chọn truyền thông tin qua 2 phép biến đổi (vai trò "cùng phía" / "ngược phía"),
       tỉ lệ trộn học từ cùng đặc trưng cặp — để mô hình tự học việc đảo cực khi phản bác.
    Đầu ra: một luồng mới, hàng cuối = LN(h_n + Σ_j α_j · v_j)."""
    def __init__(self, dim, hidden=256, max_dist=8, n_roles=2):
        super().__init__()
        self.pair = nn.Linear(4 * dim, hidden)
        self.dist_emb = nn.Embedding(max_dist + 1, hidden)
        self.spk_emb = nn.Embedding(3, hidden)
        self.root_emb = nn.Embedding(2, hidden)
        self.score = nn.Linear(hidden, 1)
        self.null_score = nn.Parameter(torch.zeros(1))
        self.role = nn.Linear(hidden, n_roles)
        self.values = nn.ModuleList([nn.Linear(dim, dim) for _ in range(n_roles)])
        self.norm = nn.LayerNorm(dim)
        self.max_dist, self.n_roles = max_dist, n_roles
        self.reset_stats()

    def reset_stats(self):
        self.st = {'dialogs': 0, 'null': 0.0, 'cand': 0, 'picked': 0,
                   'w_dist': [0.0] * (self.max_dist + 1), 'n_dist': [0] * (self.max_dist + 1),
                   'w_spk': [0.0] * 3, 'n_spk': [0] * 3, 'role1_spk': [0.0] * 3, 'w_root': 0.0}

    def forward(self, H, speakers):
        n = H.size(0)
        q, K = H[-1], H[:-1]
        f = torch.cat([q.expand_as(K), K, q * K, (q - K).abs()], dim=-1)
        dist = torch.arange(n - 1, 0, -1, device=H.device).clamp(max=self.max_dist)
        spk = torch.tensor([0 if s == speakers[-1] else (1 if s == speakers[-2] else 2) for s in speakers[:-1]], device=H.device)
        root = torch.zeros(n - 1, dtype=torch.long, device=H.device)
        root[0] = 1
        h = torch.tanh(self.pair(f) + self.dist_emb(dist) + self.spk_emb(spk) + self.root_emb(root))
        alpha = sparsemax(torch.cat([self.null_score, self.score(h).squeeze(-1)]).float())
        a = alpha[1:].to(H.dtype)
        pi = self.role(h).softmax(-1)
        V = torch.stack([v(K) for v in self.values], dim=1)                   # (n-1, R, D)
        msg = ((pi.unsqueeze(-1) * V).sum(1) * a.unsqueeze(-1)).sum(0)        # (D,)
        out = H.clone()
        out[-1] = self.norm(q + msg)
        if not self.training:
            self._log(alpha.detach(), dist.tolist(), spk.tolist(), pi.detach())
        return out

    def _log(self, alpha, dist, spk, pi):
        st, a = self.st, alpha[1:].tolist()
        st['dialogs'] += 1; st['null'] += alpha[0].item(); st['cand'] += len(a); st['picked'] += sum(x > 0 for x in a)
        st['w_root'] += a[0]
        for w, d, s, p in zip(a, dist, spk, pi[:, 1].tolist()):
            st['w_dist'][d] += w; st['n_dist'][d] += 1
            st['w_spk'][s] += w; st['n_spk'][s] += 1; st['role1_spk'][s] += p

    def report(self):
        st = self.st
        if not st['dialogs']:
            return
        print(f"--> [SHL] Phân tích cơ chế chọn lọc trên test ({st['dialogs']} hội thoại có ≥2 lượt):")
        print(f"    trọng số trung bình cho ô null (không chọn ai): {st['null'] / st['dialogs']:.3f}")
        print(f"    lượt trước được chọn (α>0): {100 * st['picked'] / max(st['cand'], 1):.1f}% — còn lại bị loại là nhiễu")
        print(f"    trọng số trung bình cho lượt gốc: {st['w_root'] / st['dialogs']:.3f}")
        print('    trọng số trung bình theo khoảng cách tới lượt cuối: ' + ', '.join(
            f'{d}:{st["w_dist"][d] / st["n_dist"][d]:.3f}' for d in range(1, self.max_dist + 1) if st['n_dist'][d]))
        names = ['cùng người với lượt cuối', 'người ở lượt ngay trước', 'người khác']
        print('    theo người nói — trọng số TB / tỉ lệ vai trò 2: ' + ' | '.join(
            f'{names[s]}: {st["w_spk"][s] / st["n_spk"][s]:.3f} / {st["role1_spk"][s] / st["n_spk"][s]:.2f}' for s in range(3) if st['n_spk'][s]))

'''

SHL_MD = ('**Selective History Layer (SHL):** RKF hiện tại chỉ lan truyền theo chuỗi (i−1 → i): CNN kernel 3 × 2 lớp và GCN/RGCN 2 lớp '
          'chỉ cho lượt cuối nhìn tới **2 lượt gần nhất**. Với hội thoại dài hơn 3 lượt (khoảng một nửa số mẫu), các lượt xa hơn, kể cả lượt gốc, '
          'không bao giờ tới được lượt cuối. SHL cho lượt cuối lấy thông tin từ **tất cả** lượt trước, không giả định ai trả lời ai:\n'
          '1. Chấm điểm liên quan cho từng lượt trước từ nội dung (so với lượt cuối), khoảng cách, quan hệ người nói và cờ lượt gốc.\n'
          '2. **Sparsemax** + một ô "không chọn ai": lượt nhiễu nhận trọng số **đúng bằng 0**.\n'
          '3. Mỗi lượt được chọn truyền thông tin qua 2 phép biến đổi (cùng phía / ngược phía), tỉ lệ trộn học được, '
          'để mô hình tự học việc đảo cực khi phản bác.\n\n'
          'SHL là luồng thứ 4 đưa vào multi-hop + classifier. Sau test, notebook in phân tích: tỉ lệ lượt bị loại, '
          'trọng số theo khoảng cách / người nói / lượt gốc.')


# ================================================================ Stanceosaurus: G = C + SHL
def apply_SHL_stance(nb):
    rep(nb, 2, "    'extra_keys': [],", "    'extra_keys': [],\n    'shl_hidden': 256,              # [SHL]")
    rep(nb, 2, "\nset_seed(config.seed)", "\nconfig.extra_keys.append('speakers')   # [SHL] cần id người nói\nset_seed(config.seed)")
    rep(nb, 5, "class MultiHopAttentionFusion(nn.Module):", SHL_SRC + "class MultiHopAttentionFusion(nn.Module):")
    rep(nb, 5, "        #EXTRA_INIT\n",
        "        self.shl = SelectiveHistoryLayer(dim, hidden=config.shl_hidden)   # [SHL]\n        self.n_extra += 1\n        #EXTRA_INIT\n")
    rep(nb, 5, "                #EXTRA_FORWARD\n",
        "                extras.append(self.shl(H, extra['speakers'][d_id]))\n                #EXTRA_FORWARD\n")
    rep(nb, 8, "test_f1, test_acc, test_per_f1, test_report_dict = evaluate_model(model, test_loader, label_names)\n",
        "model.shl.reset_stats()\n"
        "test_f1, test_acc, test_per_f1, test_report_dict = evaluate_model(model, test_loader, label_names)\n"
        "model.shl.report()\n")


def finish(nb, tag, title, desc, model_tag, ckpt_tag):
    for marker in ("        #EXTRA_INIT\n", "                #EXTRA_FORWARD\n"):
        rep(nb, 5, marker, "")
    put(nb, 0, f'# {title}\n\n{desc}\n\n---\n\n' + get(nb, 0))


nb = copy.deepcopy(base_stance)
apply_C(nb); apply_extra_frame(nb); apply_SHL_stance(nb)
finish(nb, None, 'RKF + Paper Layers + SHL (thí nghiệm G — Stanceosaurus)',
       '**Chuẩn so sánh: C (paper layers), Macro-F1 63.06.** G = C + Selective History Layer. Mọi thứ khác giữ nguyên notebook gốc.\n\n' + SHL_MD,
       None, None)
rep(nb, 2, "'best_model_path': './best_relational_fusion_stanceosaurus.pt'", "'best_model_path': './best_rkf_paperlayers+shl_stanceosaurus.pt'")
rep(nb, 8, "model_name = 'Relational Knowledge Fusion'", "model_name = 'RKF + PaperLayers+SHL'")
rep(nb, 8, "results_df.to_csv('stanceosaurus_p2_relational_fusion_results.csv', index=False)",
    "results_df.to_csv('stanceosaurus_rkf_paperlayers+shl_results.csv', index=False)")
rep(nb, 8, "        {'Model': 'SITPCL-FoT + Sparsemax (cứng)', 'Macro_F1': 36.98, 'F1_Supporting': 37.59, 'F1_Refuting': 32.91, 'F1_Other': 40.45},\n",
    "        {'Model': 'SITPCL-FoT + Sparsemax (cứng)', 'Macro_F1': 36.98, 'F1_Supporting': 37.59, 'F1_Refuting': 32.91, 'F1_Other': 40.45},\n" + REF_ROWS)
json.dump(nb, open('D:/KLTN/notebooks/01_lrkf/rkf-stance-G-paper-shl.ipynb', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('wrote rkf-stance-G-paper-shl.ipynb')


# ================================================================ ZS-CSD
ZS = 'D:/KLTN/notebooks/01_lrkf/relational-knowledge-fusion-with-zscsd.ipynb'
zbase = json.load(open(ZS, encoding='utf-8'))
for c in zbase['cells']:
    if c['cell_type'] == 'code':
        c['outputs'], c['execution_count'] = [], None


def apply_C_zs(nb):
    rep(nb, 5, "        h = self.act(adj_norm @ self.w0(H))\n        h = adj_norm @ self.w1(h)\n        return h",
        "        h = self.act(adj_norm @ self.w0(H))\n        h = self.act(adj_norm @ self.w1(h))   # [C] σ ngoài cùng như công thức (3)\n        return h")
    rep(nb, 5, "class MultiHopAttentionFusion(nn.Module):", '''class RGCN2(nn.Module):
    """[C] RGCN 2 lớp như công thức (4) của paper (xếp chồng 2 RGCNLayer)."""
    def __init__(self, dim, num_relations):
        super().__init__()
        self.l1 = RGCNLayer(dim, num_relations)
        self.l2 = RGCNLayer(dim, num_relations)

    def forward(self, H, rel_adj_list):
        return self.l2(self.l1(H, rel_adj_list), rel_adj_list)

class MultiHopAttentionFusion(nn.Module):''')
    rep(nb, 5, "        self.lrl = RGCNLayer(dim, num_relations=config.num_relations_logical)",
        "        self.lrl = RGCN2(dim, num_relations=config.num_relations_logical)   # [C]")
    rep(nb, 5, "        self.proj = nn.ModuleList([nn.Linear(dim, 1) for _ in range(3)])\n", "")
    rep(nb, 5, "                scores = self.proj[k](Hk * anchor).squeeze(-1)\n"
               "                c = torch.sigmoid(scores).unsqueeze(-1)\n"
               "                update = self.norm(c * Hk)\n",
        "                # [C] công thức (6)-(7): c = H·h_xn ; H <- λ·LN(σ(c ⊙ H)) + H\n"
        "                c = (Hk * anchor).sum(-1, keepdim=True)\n"
        "                update = self.norm(torch.sigmoid(c * Hk))\n")


def apply_SHL_zs(nb):
    rep(nb, 2, '    "num_classes": 3,', '    "num_classes": 3,\n    "shl_hidden": 256,            # [SHL]')
    rep(nb, 4, "            'relations': relations,\n", "            'relations': relations,\n            'speakers': speakers,   # [SHL]\n")
    rep(nb, 4, "        dia_idx, edges_list, relations_list, labels, doc_ids, target_types = [], [], [], [], [], []",
        "        dia_idx, edges_list, relations_list, labels, doc_ids, target_types = [], [], [], [], [], []\n        speakers_list = []")
    rep(nb, 4, "            relations_list.append(item['relations'])\n", "            relations_list.append(item['relations'])\n            speakers_list.append(item['speakers'])\n")
    rep(nb, 4, "            'relations': relations_list,\n", "            'relations': relations_list,\n            'speakers': speakers_list,\n")
    rep(nb, 5, "class MultiHopAttentionFusion(nn.Module):", SHL_SRC + "class MultiHopAttentionFusion(nn.Module):")
    rep(nb, 5, "    def forward(self, Hl, Hs, Hr, anchor_idx):\n        streams = [Hl, Hs, Hr]",
        "    def forward(self, streams, anchor_idx):\n        streams = list(streams)")
    rep(nb, 5, "        self.fusion = MultiHopAttentionFusion(dim, n_iters=config.multihop_iters, lam=config.multihop_lambda)\n"
               "        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim * 3, config.num_classes))",
        "        self.shl = SelectiveHistoryLayer(dim, hidden=config.shl_hidden)   # [SHL]\n"
        "        self.fusion = MultiHopAttentionFusion(dim, n_iters=config.multihop_iters, lam=config.multihop_lambda)\n"
        "        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim * 4, config.num_classes))")
    rep(nb, 5, "                Hr = self.lrl(H, rel_adjs)\n            else:\n                Hs, Hr = H, H\n\n            fused = self.fusion(Hl, Hs, Hr, anchor_idx=n - 1)",
        "                Hr = self.lrl(H, rel_adjs)\n"
        "                Hh = self.shl(H, kwargs['speakers'][d_id])   # [SHL]\n"
        "            else:\n                Hs, Hr, Hh = H, H, H\n\n"
        "            fused = self.fusion([Hl, Hs, Hr, Hh], anchor_idx=n - 1)")
    rep(nb, 6, "        dataLoader = self.devLoader if mode == 'dev' else self.testLoader\n",
        "        dataLoader = self.devLoader if mode == 'dev' else self.testLoader\n"
        "        if mode == 'test':\n            self.model.shl.reset_stats()\n")
    rep(nb, 6, "                self.print_paper_comparison_table(trues, preds, types, epoch_info=f\"Epoch {epoch+1}\")\n",
        "                self.print_paper_comparison_table(trues, preds, types, epoch_info=f\"Epoch {epoch+1}\")\n"
        "                self.model.shl.report()\n")


ZS_NOTE = ('Kết quả cần so: bản gốc RKF trên ZS-CSD Macro-F1 45.15 (Favor 44.82 / Against 31.33 / Neutral 59.31), Acc 46.87. '
           'Kết quả cuối = bảng in ở lần "TÌM THẤY BEST MODEL MỚI" cuối cùng.')

zc = copy.deepcopy(zbase)
apply_C_zs(zc)
rep(zc, 2, '"model_type": "Relational_Knowledge_Fusion",', '"model_type": "RKF_PaperLayers",')
put(zc, 0, '# RKF + Paper Layers (thí nghiệm C — ZS-CSD)\n\n'
           'Port đúng thí nghiệm C (tốt nhất trên Stanceosaurus: 63.06 so với 60.89) sang ZS-CSD. Chỉ đổi 3 lớp theo công thức paper: '
           'CRL có σ ngoài cùng (3), LRL là RGCN 2 lớp (4), multi-hop theo (6)–(7). Mọi thứ khác giữ nguyên notebook gốc '
           '`relational-knowledge-fusion-with-zscsd.ipynb`.\n\n' + ZS_NOTE + '\n\n---\n\n' + get(zc, 0))
json.dump(zc, open('D:/KLTN/notebooks/01_lrkf/rkf-zscsd-C-paperlayers.ipynb', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('wrote rkf-zscsd-C-paperlayers.ipynb')

zg = copy.deepcopy(zbase)
apply_C_zs(zg); apply_SHL_zs(zg)
rep(zg, 2, '"model_type": "Relational_Knowledge_Fusion",', '"model_type": "RKF_PaperLayers_SHL",')
put(zg, 0, '# RKF + Paper Layers + SHL (thí nghiệm G — ZS-CSD)\n\n'
           'G = C + Selective History Layer. So với `rkf-zscsd-C-paperlayers.ipynb` (chuẩn) và bản gốc.\n\n' + SHL_MD + '\n\n'
           + ZS_NOTE + '\n\n---\n\n' + get(zg, 0))
json.dump(zg, open('D:/KLTN/notebooks/01_lrkf/rkf-zscsd-G-paper-shl.ipynb', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('wrote rkf-zscsd-G-paper-shl.ipynb')
