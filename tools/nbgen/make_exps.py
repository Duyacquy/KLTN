"""Tạo 2 notebook thí nghiệm từ notebook v1 Stanceosaurus, mỗi notebook đổi đúng MỘT thành phần."""
import json, copy

SRC = 'D:/KLTN/notebooks/01_lrkf/relational-knowledge-fusion-with-stanceosaurus.ipynb'
base = json.load(open(SRC, encoding='utf-8'))


def get(nb, i):
    return ''.join(nb['cells'][i]['source'])


def put(nb, i, s):
    lines = s.split('\n')
    nb['cells'][i]['source'] = [l + '\n' for l in lines[:-1]] + [lines[-1]]
    if nb['cells'][i]['cell_type'] == 'code':
        nb['cells'][i]['outputs'] = []
        nb['cells'][i]['execution_count'] = None


def rep(nb, i, old, new, n=1):
    s = get(nb, i)
    assert s.count(old) == n, (i, s.count(old), old[:90])
    put(nb, i, s.replace(old, new))


def common(nb, tag, title, desc, ckpt):
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            c['outputs'], c['execution_count'] = [], None
    md = get(nb, 0)
    put(nb, 0, f'# {title}\n\n{desc}\n\n'
               f'**Mọi thứ khác giữ nguyên notebook gốc `relational-knowledge-fusion-with-stanceosaurus.ipynb`** '
               f'(seed 42, siêu tham số, biểu diễn, loss). So kết quả với bản gốc: Macro-F1 60.89, Acc 63.68.\n\n---\n\n'
               + md)
    rep(nb, 2, "'best_model_path': './best_relational_fusion_stanceosaurus.pt'",
        f"'best_model_path': './{ckpt}'")
    rep(nb, 8, "model_name = 'Relational Knowledge Fusion'", f"model_name = 'RKF + {tag}'")
    rep(nb, 8, "results_df.to_csv('stanceosaurus_p2_relational_fusion_results.csv', index=False)",
        f"results_df.to_csv('stanceosaurus_rkf_{tag.lower()}_results.csv', index=False)")
    rep(nb, 8, "        {'Model': 'SITPCL-FoT + Sparsemax (cứng)', 'Macro_F1': 36.98, 'F1_Supporting': 37.59, 'F1_Refuting': 32.91, 'F1_Other': 40.45},\n",
        "        {'Model': 'SITPCL-FoT + Sparsemax (cứng)', 'Macro_F1': 36.98, 'F1_Supporting': 37.59, 'F1_Refuting': 32.91, 'F1_Other': 40.45},\n"
        "        {'Model': 'Relational Knowledge Fusion (bản gốc)', 'Accuracy': 63.68, 'Macro_F1': 60.89, 'F1_Supporting': 58.36, 'F1_Refuting': 52.14, 'F1_Other': 72.19},\n")


# =====================================================================================
# A: Edge typing cho LRL (thay bộ luật cũ chỉ gán được ~2-3% cạnh)
# =====================================================================================
A = copy.deepcopy(base)
common(A, 'EdgeTyping', 'RKF + Edge Typing (thí nghiệm A — Stanceosaurus)',
       'Chỉ đổi **cách gán kiểu cạnh cho LRL**. Bộ luật cũ chỉ gán được nhãn thật cho khoảng 2–3% cạnh, '
       'còn lại rơi vào `summary`, nên RGCN gần như chỉ có một loại cạnh. Bản này:\n'
       '1. Bộ luật mới, độ chính xác cao (marker phải đứng đầu mệnh đề, bỏ các từ mơ hồ như "and"), dùng làm **anchor**.\n'
       '2. Một MLP nhỏ (edge typer) nhận `[h_i; h_{i-1}; h_i⊙h_{i-1}; |h_i−h_{i-1}|]` và gán kiểu cho **mọi** cạnh. '
       'Kiểu cạnh rời rạc (one-hot) ở chiều forward, gradient từ loss stance đi qua straight-through.\n'
       '3. Cạnh có anchor dùng nhãn luật, đồng thời làm nhãn cho loss phụ (CE có cân bằng lớp, trọng số 0.2).',
       'best_rkf_edgetyping_stanceosaurus.pt')

rep(A, 2, "    'multihop_lambda': 0.1,", "    'multihop_lambda': 0.1,\n    'typing_hidden': 256,\n    'aux_weight': 0.2,             # trọng số loss phụ của edge typer")

rep(A, 3, "def load_dialogue_json(json_filename, title_lookup):", r'''# --- [THÍ NGHIỆM A] Anchor độ chính xác cao: marker phải đứng ĐẦU một mệnh đề; trả -100 nếu không khớp ---
ANCHOR_RULES = [   # xét theo thứ tự ưu tiên
    ('summary', ['in short', 'overall', 'in summary', 'tldr', 'tl dr', 'bottom line', 'in conclusion',
                 'long story short', 'in other words', 'basically', 'to sum up']),
    ('contrastive', ['but', 'however', 'although', 'though', 'yet', 'nevertheless', 'whereas',
                     'on the other hand', 'even so']),
    ('causal', ['because', 'since', 'therefore', 'thus', 'hence', "that's why", 'which is why',
                'as a result', 'cause', 'bc']),
    ('succession', ['then', 'next', 'after that', 'first', 'firstly', 'secondly', 'finally', 'also',
                    'besides', 'moreover', 'furthermore', 'additionally', 'plus']),
]
_ANCHOR_PAT = [(RELATION_TO_ID[n], re.compile(r'(?:%s)\b' % '|'.join(map(re.escape, ms)))) for n, ms in ANCHOR_RULES]

def anchor_relation(curr_text):
    t = curr_text.lower().replace('\u2019', "'").replace('tl;dr', 'tldr')
    t = re.sub(r'@user|httpurl', ' ', t)
    clauses = [c.strip() for c in re.split(r'[.!?;:,\n]+', t) if c.strip()]
    for rid, pat in _ANCHOR_PAT:
        if any(pat.match(c) for c in clauses):
            return rid
    return -100

def load_dialogue_json(json_filename, title_lookup):''')
rep(A, 3, "            'relations': relations,\n",
    "            'relations': relations,\n"
    "            'anchors': [anchor_relation(sentences[i]) for i in range(1, n)],   # [THÍ NGHIỆM A]\n")
rep(A, 3, "label_names = ['Supporting', 'Refuting', 'Other']",
    "_anc = [a for x in train_df['anchors'] for a in x]\n"
    "print(f'--> [A] Anchor phủ {100 * np.mean([a >= 0 for a in _anc]):.1f}% cạnh train | phân bố: '\n"
    "      f'{ {RELATION_NAMES[k]: v for k, v in sorted(Counter(a for a in _anc if a >= 0).items())} }')\n"
    "label_names = ['Supporting', 'Refuting', 'Other']")
rep(A, 3, "def build_title_lookup", "import re\nfrom collections import Counter\n\ndef build_title_lookup")

rep(A, 4, "            'relations': item['relations'],\n", "            'relations': item['relations'],\n            'anchors': item['anchors'],\n")
rep(A, 4, "    edges_list, relations_list, labels_list = [], [], []", "    edges_list, relations_list, labels_list, anchors_list = [], [], [], []")
rep(A, 4, "        relations_list.append(sample['relations'])\n", "        relations_list.append(sample['relations'])\n        anchors_list.append(sample['anchors'])\n")
rep(A, 4, "        'relations': relations_list,\n", "        'relations': relations_list,\n        'anchors': anchors_list,\n")

rep(A, 5, "class MultiHopAttentionFusion(nn.Module):", '''class EdgeTyper(nn.Module):
    """[THÍ NGHIỆM A] Gán kiểu quan hệ cho cạnh (i-1 -> i) từ cặp biểu diễn câu."""
    def __init__(self, dim, num_relations, hidden):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(4 * dim, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, num_relations))

    def forward(self, H):                        # H: (n, D) -> logits (n-1, R), hàng k = cạnh (k -> k+1)
        cur, prev = H[1:], H[:-1]
        return self.mlp(torch.cat([cur, prev, cur * prev, (cur - prev).abs()], dim=-1))

def build_typed_adjacency(n, edges, T, device):
    """[THÍ NGHIỆM A] Như build_relational_adjacency nhưng kiểu cạnh là one-hot T (straight-through).
    Bậc chuẩn hoá tách khỏi đồ thị gradient để gradient tới edge typer không bị triệt tiêu."""
    R = T.size(1)
    A = torch.zeros(R, n, n, device=device, dtype=T.dtype)
    src = torch.tensor([i for i, _ in edges], device=device)
    dst = torch.tensor([j for _, j in edges], device=device)
    A[:, src, dst] = T.T
    A[:, dst, src] = T.T
    deg = A.detach().sum(-1, keepdim=True)
    A = A / deg.clamp(min=1.0)
    return [A[r] for r in range(R)]

class MultiHopAttentionFusion(nn.Module):''')
rep(A, 5, "counts = [sum(train_df['label'] == c) for c in range(config.num_classes)]",
    "_anc_cnt = Counter(a for x in train_df['anchors'] for a in x if a >= 0)\n"
    "anchor_weights = torch.tensor([1.0 / max(_anc_cnt[r], 1) ** 0.5 for r in range(config.num_relations_logical)])\n"
    "anchor_weights = (anchor_weights / anchor_weights.mean()).to(config.device)   # anchor lệch lớp -> cân bằng để typer không sụp về 1 lớp\n\n"
    "counts = [sum(train_df['label'] == c) for c in range(config.num_classes)]")
rep(A, 5, "        self.lrl = RGCNLayer(dim, num_relations=config.num_relations_logical)\n",
    "        self.lrl = RGCNLayer(dim, num_relations=config.num_relations_logical)\n"
    "        self.typer = EdgeTyper(dim, config.num_relations_logical, config.typing_hidden)   # [THÍ NGHIỆM A]\n"
    "        self.register_buffer('anchor_weights', anchor_weights.clone())\n"
    "        self.register_buffer('unanch_counts', torch.zeros(config.num_relations_logical))   # thống kê kiểu cạnh do typer gán\n")
rep(A, 5, "    def forward(self, input_ids, attention_mask, dia_idx, edges, relations, labels=None):",
    "    def forward(self, input_ids, attention_mask, dia_idx, edges, relations, anchors=None, labels=None):")
rep(A, 5, "        logits_list = []\n        for d_id, (st, ed) in enumerate(dia_idx):",
    "        logits_list, aux_logits, aux_targets = [], [], []\n        for d_id, (st, ed) in enumerate(dia_idx):")
rep(A, 5, "                rel_adjs = build_relational_adjacency(n, e, r, self.config.num_relations_logical, device)\n",
    "                # [THÍ NGHIỆM A] kiểu cạnh = typer (straight-through); cạnh có anchor dùng nhãn luật\n"
    "                t_logits = self.typer(H.float())                                   # (n-1, R)\n"
    "                p = t_logits.softmax(-1)\n"
    "                T = F.one_hot(p.argmax(-1), p.size(-1)).float() + p - p.detach()\n"
    "                anc = torch.tensor(anchors[d_id], device=device)\n"
    "                has = anc >= 0\n"
    "                T = torch.where(has.unsqueeze(-1), F.one_hot(anc.clamp(min=0), p.size(-1)).float(), T)\n"
    "                if has.any():\n"
    "                    aux_logits.append(t_logits[has]); aux_targets.append(anc[has])\n"
    "                if not self.training:\n"
    "                    self.unanch_counts += F.one_hot(p.argmax(-1)[~has], p.size(-1)).sum(0).float()\n"
    "                rel_adjs = build_typed_adjacency(n, e, T, device)\n")
rep(A, 5, "            loss = self.focal_criterion(logits, labels)\n",
    "            loss = self.focal_criterion(logits, labels)\n"
    "            if aux_logits:\n"
    "                aux = F.cross_entropy(torch.cat(aux_logits), torch.cat(aux_targets), weight=self.anchor_weights)\n"
    "                loss = loss + self.config.aux_weight * aux\n")
rep(A, 7, "edges=batch['edges'], relations=batch['relations'],",
    "edges=batch['edges'], relations=batch['relations'], anchors=batch['anchors'],", n=2)
rep(A, 8, "test_f1, test_acc, test_per_f1, test_report_dict = evaluate_model(model, test_loader, label_names)\n",
    "model.unanch_counts.zero_()\n"
    "test_f1, test_acc, test_per_f1, test_report_dict = evaluate_model(model, test_loader, label_names)\n"
    "_d = (model.unanch_counts / model.unanch_counts.sum().clamp(min=1) * 100).tolist()\n"
    "print('--> [A] Kiểu cạnh typer gán cho cạnh KHÔNG có anchor (test, %): '\n"
    "      + ', '.join(f'{RELATION_NAMES[r]}={v:.1f}' for r, v in enumerate(_d))\n"
    "      + '  (nếu một lớp ~100% là typer đã sụp)')\n")

# =====================================================================================
# B: Thêm luồng SIL (RGCN trên cạnh kiểu người nói)
# =====================================================================================
B = copy.deepcopy(base)
common(B, 'SIL', 'RKF + Speaker Interaction Layer (thí nghiệm B — Stanceosaurus)',
       'Chỉ **thêm một luồng tri thức thứ 4: SIL** (thay cho luồng CAL bị bỏ vì không gán được conversation act). '
       'SIL là RGCN (giống hệt LRL của bản gốc) trên đồ thị có **kiểu cạnh suy ra trực tiếp từ id người nói**, phủ 100% cạnh, không cần luật:\n'
       '- `reply_other`: lượt i trả lời lượt i-1 của **người khác**\n'
       '- `reply_self`: lượt i nối tiếp lượt i-1 của **chính mình**\n'
       '- `same_speaker`: lượt i và một lượt xa hơn (không liền kề) của cùng người nói\n'
       '- `root_link`: lượt i (i ≥ 2) nối về lượt gốc\n\n'
       'Multi-hop attention mở rộng từ 3 lên 4 luồng (thêm 1 cổng chiếu cho SIL), classifier nhận 4×768.',
       'best_rkf_sil_stanceosaurus.pt')

rep(B, 2, "    'multihop_lambda': 0.1,", "    'multihop_lambda': 0.1,\n    'num_relations_speaker': 4,     # [THÍ NGHIỆM B] reply_other, reply_self, same_speaker, root_link")
rep(B, 3, "def load_dialogue_json(json_filename, title_lookup):", '''def build_speaker_edges(speakers):
    """[THÍ NGHIỆM B] Cạnh kiểu người nói: (i, j, type) với type 0=reply_other, 1=reply_self, 2=same_speaker, 3=root_link."""
    out = []
    for i in range(1, len(speakers)):
        out.append((i - 1, i, 1 if speakers[i] == speakers[i - 1] else 0))
        out += [(j, i, 2) for j in range(i - 1) if speakers[j] == speakers[i]]
        if i >= 2:
            out.append((0, i, 3))
    return out

def load_dialogue_json(json_filename, title_lookup):''')
rep(B, 3, "            'relations': relations,\n",
    "            'relations': relations,\n            'speaker_edges': build_speaker_edges(speakers),   # [THÍ NGHIỆM B]\n")
rep(B, 3, "label_names = ['Supporting', 'Refuting', 'Other']",
    "from collections import Counter\n"
    "_sc = Counter(t for x in train_df['speaker_edges'] for _, _, t in x)\n"
    "print(f'--> [B] Cạnh SIL trên train: reply_other={_sc[0]}, reply_self={_sc[1]}, same_speaker={_sc[2]}, root_link={_sc[3]}')\n"
    "label_names = ['Supporting', 'Refuting', 'Other']")
rep(B, 4, "            'relations': item['relations'],\n", "            'relations': item['relations'],\n            'speaker_edges': item['speaker_edges'],\n")
rep(B, 4, "    edges_list, relations_list, labels_list = [], [], []", "    edges_list, relations_list, labels_list, spk_list = [], [], [], []")
rep(B, 4, "        relations_list.append(sample['relations'])\n", "        relations_list.append(sample['relations'])\n        spk_list.append(sample['speaker_edges'])\n")
rep(B, 4, "        'relations': relations_list,\n", "        'relations': relations_list,\n        'speaker_edges': spk_list,\n")

rep(B, 5, "class MultiHopAttentionFusion(nn.Module):", '''def build_speaker_adjacency(n, speaker_edges, num_types, device):
    """[THÍ NGHIỆM B] Mỗi kiểu cạnh người nói -> 1 ma trận kề, chuẩn hoá theo bậc như LRL."""
    mats = [torch.zeros(n, n, device=device) for _ in range(num_types)]
    for i, j, t in speaker_edges:
        mats[t][i, j] = 1.0
        mats[t][j, i] = 1.0
    normed = []
    for A in mats:
        deg = A.sum(dim=1)
        deg_inv = torch.where(deg > 0, 1.0 / deg, torch.zeros_like(deg))
        normed.append(torch.diag(deg_inv) @ A)
    return normed

class MultiHopAttentionFusion(nn.Module):''')
rep(B, 5, "    def __init__(self, dim, n_iters=2, lam=0.2):\n        super().__init__()\n        self.n_iters = n_iters",
    "    def __init__(self, dim, n_iters=2, lam=0.2, n_streams=3):\n        super().__init__()\n        self.n_iters = n_iters")
rep(B, 5, "        self.proj = nn.ModuleList([nn.Linear(dim, 1) for _ in range(3)])",
    "        self.proj = nn.ModuleList([nn.Linear(dim, 1) for _ in range(n_streams)])")
rep(B, 5, "    def forward(self, Hl, Hs, Hr, anchor_idx):\n        streams = [Hl, Hs, Hr]",
    "    def forward(self, streams, anchor_idx):\n        streams = list(streams)")
rep(B, 5, "        return torch.cat([s[anchor_idx] for s in streams], dim=-1)    # (3*D,)",
    "        return torch.cat([s[anchor_idx] for s in streams], dim=-1)    # (K*D,)")
rep(B, 5, "        self.fusion = MultiHopAttentionFusion(dim, n_iters=config.multihop_iters, lam=config.multihop_lambda)\n        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim * 3, config.num_classes))",
    "        self.sil = RGCNLayer(dim, num_relations=config.num_relations_speaker)   # [THÍ NGHIỆM B]\n"
    "        self.fusion = MultiHopAttentionFusion(dim, n_iters=config.multihop_iters, lam=config.multihop_lambda, n_streams=4)\n"
    "        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim * 4, config.num_classes))")
rep(B, 5, "    def forward(self, input_ids, attention_mask, dia_idx, edges, relations, labels=None):",
    "    def forward(self, input_ids, attention_mask, dia_idx, edges, relations, speaker_edges=None, labels=None):")
rep(B, 5, "                Hr = self.lrl(H, rel_adjs)\n            else:\n                Hs, Hr = H, H\n\n            fused = self.fusion(Hl, Hs, Hr, anchor_idx=n - 1)",
    "                Hr = self.lrl(H, rel_adjs)\n"
    "                spk_adjs = build_speaker_adjacency(n, speaker_edges[d_id], self.config.num_relations_speaker, device)\n"
    "                Hp = self.sil(H, spk_adjs)\n"
    "            else:\n                Hs, Hr, Hp = H, H, H\n\n"
    "            fused = self.fusion([Hl, Hs, Hr, Hp], anchor_idx=n - 1)")
rep(B, 7, "edges=batch['edges'], relations=batch['relations'],",
    "edges=batch['edges'], relations=batch['relations'], speaker_edges=batch['speaker_edges'],", n=2)

for nb, path in ((A, 'D:/KLTN/notebooks/01_lrkf/rkf-stance-A-edgetyping.ipynb'), (B, 'D:/KLTN/notebooks/01_lrkf/rkf-stance-B-sil.ipynb')):
    json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('wrote', path)
