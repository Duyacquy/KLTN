"""STSP v2 — Selective-Typed Stance Propagation, đặt trên RKF-C. Tạo stsp2-stance.ipynb và stsp2-zscsd.ipynb."""
import json, copy, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
g = {'__name__': 'lib'}
exec(open(os.path.join(HERE, 'make_exp_de.py'), encoding='utf-8').read().split("if __name__ != '__main__'")[0], g)
get, put, rep, apply_C, apply_extra_frame, base_stance, REF_ROWS = (g[k] for k in ('get', 'put', 'rep', 'apply_C', 'apply_extra_frame', 'base', 'REF_ROWS'))
h = {'__name__': 'lib', '__file__': os.path.join(HERE, 'make_exp_g.py')}
exec(open(os.path.join(HERE, 'make_exp_g.py'), encoding='utf-8').read().split('# ================================================================ Stanceosaurus')[0], h)
SPARSEMAX_SRC = h['SHL_SRC'].split('class SelectiveHistoryLayer')[0]
gz = {'__name__': 'lib', '__file__': os.path.join(HERE, 'make_exp_g.py')}
_zs_src = open(os.path.join(HERE, 'make_exp_g.py'), encoding='utf-8').read()
exec(_zs_src.split('# ================================================================ ZS-CSD')[0].split('# ================================================================ Stanceosaurus')[0]
     + 'ZS_PART = True\n' + _zs_src.split('# ================================================================ ZS-CSD')[1].split('def apply_SHL_zs')[0], gz)
apply_C_zs, zbase = gz['apply_C_zs'], gz['zbase']


def rex(nb, i, pattern, new):
    s = get(nb, i)
    s2, k = re.subn(pattern, lambda m: new, s)
    assert k == 1, (i, k, pattern[:80])
    put(nb, i, s2)


STSP_SRC = SPARSEMAX_SRC + r'''class SelectiveStancePropagation(nn.Module):
    """[STSP v2] Selective-Typed Stance Propagation — lan truyền LẬP TRƯỜNG từ TẤT CẢ các lượt trước.

    Duyệt các lượt theo thứ tự i = 0..n-1 (nhân quả):
        q_k   = softmax(z_k)                                   lập trường đã suy ra của lượt k < i
        α_ik  = sparsemax([null, s_ik])                         lượt nào đáng dựa vào; lượt nhiễu -> α = 0
        π_ik  = softmax(r_ik)                                   quan hệ của i với k: cùng phía / ngược phía / độc lập
        T_ik  = Σ_r π_ikr · T_r                                 ma trận 3x3 biến lập trường của k thành gợi ý cho i
        z_i   = ℓ_i + Σ_k α_ik · T_ik q_k                       ℓ_i: logit cục bộ của lượt i (từ RKF)
    s_ik và r_ik tính từ: nội dung (h_i, h_k, h_i⊙h_k, |h_i−h_k|), khoảng cách i−k, quan hệ người nói
    (cùng người với i / người ở lượt ngay trước i / người khác), cờ lượt gốc, và chính q_k (lượt nguồn mơ hồ
    hoặc trung lập có thể bị bỏ qua). Không giả định lượt i chỉ trả lời lượt i−1.
    T_r khởi tạo có nghĩa: cùng phía = I, ngược phía = đổi Favor↔Against (giữ Neutral), độc lập = 0; sau đó học tự do."""
    def __init__(self, dim, num_classes=3, hidden=256, max_dist=8, init_scale=1.0):
        super().__init__()
        self.pair = nn.Linear(4 * dim, hidden)
        self.dist_emb = nn.Embedding(max_dist + 1, hidden)
        self.spk_emb = nn.Embedding(3, hidden)
        self.root_emb = nn.Embedding(2, hidden)
        self.conf = nn.Linear(num_classes, hidden)
        self.score = nn.Linear(hidden, 1)
        self.null_score = nn.Parameter(torch.zeros(1))
        self.role = nn.Linear(hidden, 3)
        eye = torch.eye(num_classes)
        flip = eye.clone()
        flip[[0, 1]] = flip[[1, 0]]
        self.T = nn.Parameter(torch.stack([eye, flip, torch.zeros_like(eye)]) * init_scale)
        self.max_dist = max_dist
        self.reset_stats()

    def reset_stats(self):
        self.st = {'dialogs': 0, 'null': 0.0, 'cand': 0, 'picked': 0, 'w_root': 0.0,
                   'w_dist': [0.0] * (self.max_dist + 1), 'n_dist': [0] * (self.max_dist + 1),
                   'w_spk': [0.0] * 3, 'n_spk': [0] * 3, 'pi_spk': [[0.0] * 3 for _ in range(3)]}
        self.log = {'local': [], 'final': []}

    def forward(self, local, H, speakers):
        local, H = local.float(), H.float()
        n = local.size(0)
        zs, qs = [local[0]], [local[0].softmax(-1)]
        for i in range(1, n):
            K, q = H[:i], H[i]
            Q = torch.stack(qs)                                                    # (i, C)
            f = torch.cat([q.expand_as(K), K, q * K, (q - K).abs()], dim=-1)
            dist = torch.arange(i, 0, -1, device=H.device).clamp(max=self.max_dist)
            spk = torch.tensor([0 if s == speakers[i] else (1 if s == speakers[i - 1] else 2) for s in speakers[:i]], device=H.device)
            root = torch.zeros(i, dtype=torch.long, device=H.device)
            root[0] = 1
            hk = torch.tanh(self.pair(f) + self.dist_emb(dist) + self.spk_emb(spk) + self.root_emb(root) + self.conf(Q))
            alpha = sparsemax(torch.cat([self.null_score, self.score(hk).squeeze(-1)]))
            pi = self.role(hk).softmax(-1)                                         # (i, 3)
            Tm = torch.einsum('kr,rab->kab', pi, self.T)                           # (i, C, C)
            msg = torch.einsum('k,kab,kb->a', alpha[1:], Tm, Q)
            z = local[i] + msg
            zs.append(z)
            qs.append(z.softmax(-1))
            if i == n - 1 and not self.training:
                self._log(alpha.detach(), dist.tolist(), spk.tolist(), pi.detach())
        if not self.training:
            self.log['local'].append(int(local[-1].argmax()))
            self.log['final'].append(int(zs[-1].argmax()))
        return torch.stack(zs)                                                     # (n, C)

    def _log(self, alpha, dist, spk, pi):
        st, a = self.st, alpha[1:].tolist()
        st['dialogs'] += 1; st['null'] += alpha[0].item(); st['cand'] += len(a); st['picked'] += sum(x > 0 for x in a)
        st['w_root'] += a[0]
        for w, d, s, p in zip(a, dist, spk, pi.tolist()):
            st['w_dist'][d] += w; st['n_dist'][d] += 1
            st['w_spk'][s] += w; st['n_spk'][s] += 1
            for r in range(3):
                st['pi_spk'][s][r] += p[r]

    def report(self, trues, label_names):
        st = self.st
        print('\n--> [STSP v2] PHÂN TÍCH TRÊN TEST')
        if st['dialogs']:
            print(f"    Lượt cuối ({st['dialogs']} hội thoại ≥2 lượt): trọng số null TB {st['null'] / st['dialogs']:.3f} | "
                  f"lượt trước được chọn (α>0) {100 * st['picked'] / max(st['cand'], 1):.1f}% | trọng số TB cho lượt gốc {st['w_root'] / st['dialogs']:.3f}")
            print('    Trọng số TB theo khoảng cách: ' + ', '.join(
                f'{d}:{st["w_dist"][d] / st["n_dist"][d]:.3f}' for d in range(1, self.max_dist + 1) if st['n_dist'][d]))
            names = ['cùng người với lượt cuối', 'người ở lượt ngay trước', 'người khác']
            for s in range(3):
                if st['n_spk'][s]:
                    p = [x / st['n_spk'][s] for x in st['pi_spk'][s]]
                    print(f'    {names[s]:<26}: trọng số TB {st["w_spk"][s] / st["n_spk"][s]:.3f} | '
                          f'quan hệ cùng phía {p[0]:.2f} / ngược phía {p[1]:.2f} / độc lập {p[2]:.2f}')
        T = self.T.detach().cpu().numpy()
        for r, name in enumerate(['cùng phía', 'ngược phía', 'độc lập']):
            print(f'    T[{name}] (hàng = gợi ý cho lượt hiện tại, cột = lập trường lượt nguồn, thứ tự {label_names}):')
            for row in T[r]:
                print('        ' + '  '.join(f'{v:+.2f}' for v in row))
        loc, fin = self.log['local'], self.log['final']
        if len(loc) == len(trues) and len(trues):
            f_loc = f1_score(trues, loc, average='macro', labels=[0, 1, 2], zero_division=0) * 100
            f_fin = f1_score(trues, fin, average='macro', labels=[0, 1, 2], zero_division=0) * 100
            changed = [k for k in range(len(trues)) if loc[k] != fin[k]]
            helped = sum(fin[k] == trues[k] for k in changed)
            hurt = sum(loc[k] == trues[k] for k in changed)
            print(f'    Macro-F1 chỉ dùng ℓ_n (không lan truyền): {f_loc:.2f} | có lan truyền: {f_fin:.2f}')
            print(f'    Lan truyền đổi dự đoán {len(changed)}/{len(trues)} mẫu: sửa đúng {helped}, làm sai {hurt}, sai->sai {len(changed) - helped - hurt}')

'''

TURN_LABEL_SRC = r'''def attach_turn_labels(samples):
    """[STSP v2] Nhãn lượt trung gian: nhãn của lượt j = nhãn của mẫu có lượt j làm lượt cuối,
    khớp theo (target, câu trước, câu j); lượt đầu cửa sổ khớp theo (target, câu) nếu duy nhất. Chỉ dùng khi TRAIN."""
    m3, m2 = {}, {}
    for x in samples:
        s, t = x['sentences'], x['target']
        m3.setdefault((t, s[-2] if len(s) > 1 else None, s[-1]), set()).add(x['label'])
        m2.setdefault((t, s[-1]), set()).add(x['label'])
    hit = tot = 0
    for x in samples:
        s, t, out = x['sentences'], x['target'], []
        for j in range(len(s) - 1):
            L = m3.get((t, s[j - 1] if j else None, s[j]))
            if not L and j == 0:
                L = m2.get((t, s[0]))
            out.append(next(iter(L)) if L and len(L) == 1 else -100)
        out.append(-100)                       # lượt cuối dùng nhãn chính
        x['turn_labels'] = out
        hit += sum(v >= 0 for v in out[:-1]); tot += len(out) - 1
    return 100 * hit / max(tot, 1)

'''

STSP_MD = ('# STSP v2 — Selective-Typed Stance Propagation\n\n'
           '**Ý tưởng:** lập trường của một lượt được **suy ra từ toàn bộ các lượt trước**, không chỉ từ lượt cha hay lượt trước của cùng người '
           '(STSP v1). Không giả định lượt i trả lời lượt i−1.\n\n'
           '1. **Logit cục bộ ℓ_i** cho **mọi** lượt, từ RKF-C (LKL + CRL + LRL + multi-hop, cùng classifier).\n'
           '2. Duyệt lượt theo thứ tự thời gian. Với lượt i, mỗi lượt trước k có:\n'
           '   - **độ đáng tin α_ik** (sparsemax + ô "không chọn ai"): lượt nhiễu, lạc đề hay mơ hồ nhận trọng số **đúng bằng 0**;\n'
           '   - **kiểu quan hệ π_ik** ∈ {cùng phía, ngược phía, độc lập}, mỗi kiểu là một ma trận 3×3 T_r học được '
           '(khởi tạo: cùng phía = giữ nguyên, ngược phía = đổi Favor↔Against).\n'
           '   α và π tính từ nội dung (so lượt i với lượt k), khoảng cách, quan hệ người nói, cờ lượt gốc và chính lập trường q_k đã suy ra.\n'
           '3. **z_i = ℓ_i + Σ_k α_ik · T_ik · q_k**, q_i = softmax(z_i) rồi tiếp tục cho lượt sau. Lập trường lan truyền dần qua cả hội thoại, '
           'kể cả qua chuỗi "A phản bác B, B phản bác C".\n'
           '4. **Giám sát mọi lượt** khi train: loss chính trên lượt cuối + β·loss trên các lượt trung gian có nhãn (nhãn lấy từ mẫu có lượt đó làm '
           'lượt cuối). Nhờ vậy T và α được học từ rất nhiều cặp lượt, không chỉ từ lượt cuối. Lúc test chỉ dùng dự đoán của mô hình.\n\n'
           '**Khác STSP v1:** nguồn lan truyền = mọi lượt trước (v1: đúng 2 nguồn cố định), có chọn lọc + loại nhiễu, kiểu quan hệ được học theo từng cặp '
           '(v1: chỉ 2 ma trận cố định theo cấu trúc reply), đặt trên RKF-C thay cho khung riêng.\n\n'
           '**Sau test**, notebook in: Macro-F1 khi chỉ dùng ℓ_n vs có lan truyền; số mẫu được lan truyền sửa đúng / làm sai; trọng số theo khoảng cách, '
           'người nói, lượt gốc; tỉ lệ cùng phía / ngược phía theo người nói; 3 ma trận T đã học.\n\n')

# ================================================================ Stanceosaurus
nb = copy.deepcopy(base_stance)
apply_C(nb)
apply_extra_frame(nb)
rep(nb, 2, "    'extra_keys': [],",
    "    'extra_keys': [],\n    'stsp_hidden': 256,             # [STSP v2]\n    'stsp_aux_weight': 0.5,         # [STSP v2] β: trọng số loss trên lượt trung gian")
rep(nb, 2, "\nset_seed(config.seed)", "\nconfig.extra_keys += ['speakers', 'turn_labels']   # [STSP v2]\nset_seed(config.seed)")
rep(nb, 3, "def load_dialogue_json(json_filename, title_lookup):", TURN_LABEL_SRC + "def load_dialogue_json(json_filename, title_lookup):")
rep(nb, 3, "    return pd.DataFrame(dialogues)",
    "    cov = attach_turn_labels(dialogues)   # [STSP v2]\n"
    "    print(f'--> [STSP v2] {json_filename}: {cov:.1f}% lượt trung gian có nhãn')\n"
    "    return pd.DataFrame(dialogues)")
rep(nb, 5, "class MultiHopAttentionFusion(nn.Module):", STSP_SRC + "class MultiHopAttentionFusion(nn.Module):")
rep(nb, 5, "        return torch.cat([s[anchor_idx] for s in streams], dim=-1)    # (K*D,)",
    "        return torch.cat(streams, dim=-1)    # [STSP v2] (N, K*D): trả về MỌI lượt để có logit cục bộ cho từng lượt")
rep(nb, 5, "        #EXTRA_INIT\n", "        self.stsp = SelectiveStancePropagation(dim, config.num_classes, hidden=config.stsp_hidden)   # [STSP v2]\n")
rep(nb, 5, "                #EXTRA_FORWARD\n", "")
rep(nb, 5, "        logits_list = []\n        for d_id, (st, ed) in enumerate(dia_idx):",
    "        logits_list, aux_z, aux_y = [], [], []\n        for d_id, (st, ed) in enumerate(dia_idx):")
rex(nb, 5, r"            fused = self\.fusion\(\[Hl, Hs, Hr\] \+ extras, anchor_idx=n - 1\)[^\n]*\n            logits_list\.append\(fused\)\n\n"
           r"        stance_features = torch\.stack\(logits_list\)\n        logits = self\.classifier\(stance_features\)\n\n"
           r"        loss = None\n        if labels is not None:\n            loss = self\.focal_criterion\(logits, labels\)\n",
    "            fused_all = self.fusion([Hl, Hs, Hr] + extras, anchor_idx=n - 1)      # (n, 3D)\n"
    "            local = self.classifier(fused_all)                                    # ℓ_i cho mọi lượt\n"
    "            z = self.stsp(local, H, extra['speakers'][d_id])                      # [STSP v2] (n, C)\n"
    "            logits_list.append(z[-1])\n"
    "            if self.training:\n"
    "                y = torch.tensor(extra['turn_labels'][d_id][:n], device=device)\n"
    "                keep = y >= 0\n"
    "                if keep.any():\n"
    "                    aux_z.append(z[keep]); aux_y.append(y[keep])\n\n"
    "        logits = torch.stack(logits_list)\n\n"
    "        loss = None\n"
    "        if labels is not None:\n"
    "            loss = self.focal_criterion(logits, labels)\n"
    "            if aux_z:\n"
    "                loss = loss + self.config.stsp_aux_weight * self.focal_criterion(torch.cat(aux_z), torch.cat(aux_y))\n")
rep(nb, 8, "test_f1, test_acc, test_per_f1, test_report_dict = evaluate_model(model, test_loader, label_names)\n",
    "model.stsp.reset_stats()\n"
    "test_f1, test_acc, test_per_f1, test_report_dict = evaluate_model(model, test_loader, label_names)\n"
    "model.stsp.report(test_df['label'].tolist(), label_names)\n")
rep(nb, 2, "'best_model_path': './best_relational_fusion_stanceosaurus.pt'", "'best_model_path': './best_stsp2_stanceosaurus.pt'")
rep(nb, 8, "model_name = 'Relational Knowledge Fusion'", "model_name = 'STSP v2 (RKF-C + Selective-Typed Stance Propagation)'")
rep(nb, 8, "results_df.to_csv('stanceosaurus_p2_relational_fusion_results.csv', index=False)", "results_df.to_csv('stanceosaurus_stsp2_results.csv', index=False)")
rep(nb, 8, "        {'Model': 'SITPCL-FoT + Sparsemax (cứng)', 'Macro_F1': 36.98, 'F1_Supporting': 37.59, 'F1_Refuting': 32.91, 'F1_Other': 40.45},\n",
    "        {'Model': 'SITPCL-FoT + Sparsemax (cứng)', 'Macro_F1': 36.98, 'F1_Supporting': 37.59, 'F1_Refuting': 32.91, 'F1_Other': 40.45},\n" + REF_ROWS)
put(nb, 0, STSP_MD + '**Dataset: Stanceosaurus.** Chuẩn so sánh: RKF-C (paper layers), Macro-F1 63.06. '
           'Mọi thứ khác giữ nguyên notebook gốc (seed 42, siêu tham số, biểu diễn, loss).\n\n---\n\n' + get(nb, 0))
json.dump(nb, open('D:/KLTN/notebooks/02_stsp/stsp2-stance.ipynb', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('wrote stsp2-stance.ipynb')

# ================================================================ ZS-CSD
zn = copy.deepcopy(zbase)
apply_C_zs(zn)
rep(zn, 2, '    "num_classes": 3,',
    '    "num_classes": 3,\n    "stsp_hidden": 256,           # [STSP v2]\n    "stsp_aux_weight": 0.5,       # [STSP v2] β: trọng số loss trên lượt trung gian')
rep(zn, 2, '"model_type": "Relational_Knowledge_Fusion",', '"model_type": "STSP_v2",')
rep(zn, 4, "class DataProcessorP2:", TURN_LABEL_SRC + "class DataProcessorP2:")
rep(zn, 4, "        content = json.load(open(file_path, 'r', encoding='utf-8'))\n",
    "        content = json.load(open(file_path, 'r', encoding='utf-8'))\n"
    "        cov = attach_turn_labels(content)   # [STSP v2] tính trên cả split trước khi cắt debug\n"
    "        print(f'--> [STSP v2] {mode}: {cov:.1f}% lượt trung gian có nhãn')\n")
rep(zn, 4, "            'relations': relations,\n",
    "            'relations': relations,\n            'speakers': speakers,                   # [STSP v2]\n"
    "            'turn_labels': dialogue['turn_labels'],  # [STSP v2]\n")
rep(zn, 4, "        dia_idx, edges_list, relations_list, labels, doc_ids, target_types = [], [], [], [], [], []",
    "        dia_idx, edges_list, relations_list, labels, doc_ids, target_types = [], [], [], [], [], []\n        speakers_list, turn_labels_list = [], []")
rep(zn, 4, "            relations_list.append(item['relations'])\n",
    "            relations_list.append(item['relations'])\n            speakers_list.append(item['speakers'])\n            turn_labels_list.append(item['turn_labels'])\n")
rep(zn, 4, "            'relations': relations_list,\n",
    "            'relations': relations_list,\n            'speakers': speakers_list,\n            'turn_labels': turn_labels_list,\n")
rep(zn, 5, "class MultiHopAttentionFusion(nn.Module):", STSP_SRC + "class MultiHopAttentionFusion(nn.Module):")
rep(zn, 5, "        return torch.cat([s[anchor_idx] for s in streams], dim=-1)   # (3*D,)",
    "        return torch.cat(streams, dim=-1)   # [STSP v2] (N, 3*D): trả về MỌI lượt")
rep(zn, 5, "        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim * 3, config.num_classes))\n",
    "        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim * 3, config.num_classes))\n"
    "        self.stsp = SelectiveStancePropagation(dim, config.num_classes, hidden=config.stsp_hidden)   # [STSP v2]\n")
rep(zn, 5, "        logits_list = []\n        for d_id, (st, ed) in enumerate(dia_idx):",
    "        logits_list, aux_z, aux_y = [], [], []\n        for d_id, (st, ed) in enumerate(dia_idx):")
rex(zn, 5, r"            fused = self\.fusion\(Hl, Hs, Hr, anchor_idx=n - 1\)\n            logits_list\.append\(fused\)\n\n"
           r"        stance_features = torch\.stack\(logits_list\)\n        logits = self\.classifier\(stance_features\)\n\n"
           r"        loss = None\n        if label is not None:\n            loss = self\.criterion\(logits, label\)\n",
    "            fused_all = self.fusion(Hl, Hs, Hr, anchor_idx=n - 1)               # (n, 3D)\n"
    "            local = self.classifier(fused_all)                                  # ℓ_i cho mọi lượt\n"
    "            z = self.stsp(local, H, kwargs['speakers'][d_id])                   # [STSP v2] (n, C)\n"
    "            logits_list.append(z[-1])\n"
    "            if self.training:\n"
    "                y = torch.tensor(kwargs['turn_labels'][d_id][:n], device=out.device)\n"
    "                keep = y >= 0\n"
    "                if keep.any():\n"
    "                    aux_z.append(z[keep]); aux_y.append(y[keep])\n\n"
    "        logits = torch.stack(logits_list)\n\n"
    "        loss = None\n"
    "        if label is not None:\n"
    "            loss = self.criterion(logits, label)\n"
    "            if aux_z:\n"
    "                loss = loss + self.config.stsp_aux_weight * self.criterion(torch.cat(aux_z), torch.cat(aux_y))\n")
rep(zn, 6, "        dataLoader = self.devLoader if mode == 'dev' else self.testLoader\n",
    "        dataLoader = self.devLoader if mode == 'dev' else self.testLoader\n"
    "        if mode == 'test':\n            self.model.stsp.reset_stats()\n")
rep(zn, 6, "                self.print_paper_comparison_table(trues, preds, types, epoch_info=f\"Epoch {epoch+1}\")\n",
    "                self.print_paper_comparison_table(trues, preds, types, epoch_info=f\"Epoch {epoch+1}\")\n"
    "                self.model.stsp.report(list(trues), ['Favor', 'Against', 'Neutral'])\n")
put(zn, 0, STSP_MD + '**Dataset: ZS-CSD** (100% lượt trung gian có nhãn). Chuẩn so sánh: `rkf-zscsd-C-paperlayers.ipynb` '
           '(và bản gốc RKF: Macro-F1 45.15, Acc 46.87). Mọi thứ khác giữ nguyên notebook gốc. '
           'Kết quả cuối = bảng in ở lần "TÌM THẤY BEST MODEL MỚI" cuối cùng.\n\n---\n\n' + get(zn, 0))
json.dump(zn, open('D:/KLTN/notebooks/02_stsp/stsp2-zscsd.ipynb', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('wrote stsp2-zscsd.ipynb')
