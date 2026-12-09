"""Thí nghiệm D (C + SIL) và E (C + CAL), chuẩn mới = C (paper layers, Macro-F1 63.06)."""
import json, copy, sys

SRC = 'D:/KLTN/notebooks/01_lrkf/relational-knowledge-fusion-with-stanceosaurus.ipynb'
base = json.load(open(SRC, encoding='utf-8'))
for c in base['cells']:
    if c['cell_type'] == 'code':
        c['outputs'], c['execution_count'] = [], None


def get(nb, i):
    return ''.join(nb['cells'][i]['source'])


def put(nb, i, s):
    lines = s.split('\n')
    nb['cells'][i]['source'] = [l + '\n' for l in lines[:-1]] + [lines[-1]]


def rep(nb, i, old, new, n=1):
    s = get(nb, i)
    assert s.count(old) == n, (i, s.count(old), old[:90])
    put(nb, i, s.replace(old, new))


# ---------------------------------------------------------------- C: paper layers
def apply_C(nb):
    rep(nb, 5, "        h = self.act(adj_norm @ self.w0(H))\n        h = adj_norm @ self.w1(h)\n        return h",
        "        h = self.act(adj_norm @ self.w0(H))\n        h = self.act(adj_norm @ self.w1(h))   # [C] σ ngoài cùng như công thức (3)\n        return h")
    rep(nb, 5, "class MultiHopAttentionFusion(nn.Module):", '''class RGCN2(nn.Module):
    """[C] RGCN 2 lớp như công thức (4)/(5) của paper (xếp chồng 2 RGCNLayer)."""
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
    rep(nb, 5, "                scores = self.proj[k](Hk * anchor).squeeze(-1)        # (N,) — tương tác nhân với anchor\n"
               "                c = torch.sigmoid(scores).unsqueeze(-1)               # (N, 1)\n"
               "                update = self.norm(c * Hk)\n",
        "                # [C] công thức (6)-(7): c = H·h_xn ; H <- λ·LN(σ(c ⊙ H)) + H\n"
        "                c = (Hk * anchor).sum(-1, keepdim=True)               # (N, 1)\n"
        "                update = self.norm(torch.sigmoid(c * Hk))\n")


# ---------------------------------------------------------------- khung cho luồng thêm (SIL / CAL)
def apply_extra_frame(nb):
    rep(nb, 2, "    'multihop_lambda': 0.1,", "    'multihop_lambda': 0.1,\n    'extra_keys': [],               # khoá dữ liệu phụ của các luồng thêm (SIL/CAL)")
    rep(nb, 4, "            'relations': item['relations'],\n",
        "            'relations': item['relations'],\n            **{k: item[k] for k in config.extra_keys},\n")
    rep(nb, 4, "    edges_list, relations_list, labels_list = [], [], []",
        "    edges_list, relations_list, labels_list = [], [], []\n    extra_lists = {k: [] for k in config.extra_keys}")
    rep(nb, 4, "        relations_list.append(sample['relations'])\n",
        "        relations_list.append(sample['relations'])\n        for k in config.extra_keys:\n            extra_lists[k].append(sample[k])\n")
    rep(nb, 4, "        'relations': relations_list,\n", "        'relations': relations_list,\n        **extra_lists,\n")
    rep(nb, 5, "    def forward(self, Hl, Hs, Hr, anchor_idx):\n        streams = [Hl, Hs, Hr]",
        "    def forward(self, streams, anchor_idx):\n        streams = list(streams)")
    rep(nb, 5, "        return torch.cat([s[anchor_idx] for s in streams], dim=-1)    # (3*D,)",
        "        return torch.cat([s[anchor_idx] for s in streams], dim=-1)    # (K*D,)")
    rep(nb, 5, "        self.fusion = MultiHopAttentionFusion(dim, n_iters=config.multihop_iters, lam=config.multihop_lambda)\n"
               "        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim * 3, config.num_classes))",
        "        self.n_extra = 0\n        #EXTRA_INIT\n"
        "        self.fusion = MultiHopAttentionFusion(dim, n_iters=config.multihop_iters, lam=config.multihop_lambda)\n"
        "        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim * (3 + self.n_extra), config.num_classes))")
    rep(nb, 5, "    def forward(self, input_ids, attention_mask, dia_idx, edges, relations, labels=None):",
        "    def forward(self, input_ids, attention_mask, dia_idx, edges, relations, labels=None, **extra):")
    rep(nb, 5, "                Hr = self.lrl(H, rel_adjs)\n            else:\n                Hs, Hr = H, H\n\n            fused = self.fusion(Hl, Hs, Hr, anchor_idx=n - 1)",
        "                Hr = self.lrl(H, rel_adjs)\n                extras = []\n                #EXTRA_FORWARD\n"
        "            else:\n                Hs, Hr = H, H\n                extras = [H] * self.n_extra\n\n"
        "            fused = self.fusion([Hl, Hs, Hr] + extras, anchor_idx=n - 1)")
    rep(nb, 7, "edges=batch['edges'], relations=batch['relations'],",
        "edges=batch['edges'], relations=batch['relations'], **{k: batch[k] for k in config.extra_keys},", n=2)


# ---------------------------------------------------------------- SIL
def apply_SIL(nb):
    rep(nb, 2, "    'extra_keys': [],", "    'extra_keys': [],\n    'num_relations_speaker': 4,     # [SIL] reply_other, reply_self, same_speaker, root_link")
    rep(nb, 2, "\nset_seed(config.seed)", "\nconfig.extra_keys.append('speaker_edges')   # [SIL]\nset_seed(config.seed)")
    rep(nb, 3, "def load_dialogue_json(json_filename, title_lookup):", '''def build_speaker_edges(speakers):
    """[SIL] Cạnh kiểu người nói: (i, j, type) với type 0=reply_other, 1=reply_self, 2=same_speaker, 3=root_link."""
    out = []
    for i in range(1, len(speakers)):
        out.append((i - 1, i, 1 if speakers[i] == speakers[i - 1] else 0))
        out += [(j, i, 2) for j in range(i - 1) if speakers[j] == speakers[i]]
        if i >= 2:
            out.append((0, i, 3))
    return out

def load_dialogue_json(json_filename, title_lookup):''')
    rep(nb, 3, "            'relations': relations,\n",
        "            'relations': relations,\n            'speaker_edges': build_speaker_edges(speakers),   # [SIL]\n")
    rep(nb, 3, "label_names = ['Supporting', 'Refuting', 'Other']",
        "from collections import Counter\n"
        "_sc = Counter(t for x in train_df['speaker_edges'] for _, _, t in x)\n"
        "print(f'--> [SIL] Cạnh trên train: reply_other={_sc[0]}, reply_self={_sc[1]}, same_speaker={_sc[2]}, root_link={_sc[3]}')\n"
        "label_names = ['Supporting', 'Refuting', 'Other']")
    rep(nb, 5, "class MultiHopAttentionFusion(nn.Module):", '''def build_speaker_adjacency(n, speaker_edges, num_types, device):
    """[SIL] Mỗi kiểu cạnh người nói -> 1 ma trận kề, chuẩn hoá theo bậc như LRL."""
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
    rep(nb, 5, "        #EXTRA_INIT\n",
        "        self.sil = RGCN2(dim, num_relations=config.num_relations_speaker)   # [SIL]\n        self.n_extra += 1\n        #EXTRA_INIT\n")
    rep(nb, 5, "                #EXTRA_FORWARD\n",
        "                extras.append(self.sil(H, build_speaker_adjacency(n, extra['speaker_edges'][d_id], self.config.num_relations_speaker, device)))\n"
        "                #EXTRA_FORWARD\n")


# ---------------------------------------------------------------- CAL
ACT_RULES_SRC = r'''# [CAL] 8 conversation act theo Table I của paper; luật gán theo lượt hiện tại, không khớp -> 'Other'
ACT_NAMES = ['Summarize', 'Suggestion', 'Disagreement', 'Agreement', 'Refusal', 'Question', 'Clarification', 'Other']
ACT_RULES = [   # (act, marker đứng đầu mệnh đề, marker ở bất kỳ đâu) — xét theo thứ tự ưu tiên
    ('Clarification', [], ['i mean', 'i meant', 'to clarify', 'what i said', 'i was saying', "i'm saying",
                           'my point is', "i'm not saying", 'i never said', "i didn't say"]),
    ('Summarize', ['in short', 'overall', 'in summary', 'tldr', 'tl dr', 'bottom line', 'in conclusion',
                   'long story short', 'in other words', 'basically', 'to sum up'], []),
    ('Refusal', ['no thanks', 'no thank you'], ['i refuse', "i won't", 'i will not', 'not interested', "i'm not going to"]),
    ('Disagreement', ['no', 'nope', 'wrong', 'false', 'nonsense'],
                     ['disagree', 'not true', "that's false", 'bullshit', "you're wrong", 'you are wrong',
                      'incorrect', 'misleading', "that's a lie", "you're lying", 'you are lying', 'debunked']),
    ('Agreement', ['yes', 'yep', 'yeah', 'exactly', 'agreed', 'absolutely', 'true', 'indeed'],
                  ['i agree', 'well said', 'so true', "that's right", "you're right", 'good point', 'fair point', 'true that']),
    ('Suggestion', ['maybe you', 'how about', 'why not', "let's", 'try'],
                   ['you should', 'we should', 'i suggest', 'i recommend', 'you need to', 'you might want']),
    ('Question', ['why', 'how', 'what', 'who', 'where', 'when', 'is it', 'are you', 'do you', 'does',
                  'did', 'can you', 'is this', 'is that'], ['?']),
]
_ACT_PAT = []
for _name, _starts, _anys in ACT_RULES:
    _sp = re.compile(r'(?:%s)\b' % '|'.join(map(re.escape, _starts))) if _starts else None
    _words = [m for m in _anys if m != '?']
    _ap = re.compile(r'(?<!\w)(?:%s)(?!\w)' % '|'.join(map(re.escape, _words))) if _words else None
    _ACT_PAT.append((ACT_NAMES.index(_name), _sp, _ap, '?' in _anys))

def classify_conversation_act(curr_text):
    t = curr_text.lower().replace('\u2019', "'").replace('tl;dr', 'tldr')
    t = re.sub(r'@user|httpurl', ' ', t)
    clauses = [c.strip() for c in re.split(r'[.!?;:,\n]+', t) if c.strip()]
    for aid, sp, ap, q in _ACT_PAT:
        if (sp is not None and any(sp.match(c) for c in clauses)) or (q and '?' in t) or (ap is not None and ap.search(t)):
            return aid
    return ACT_NAMES.index('Other')

def load_dialogue_json(json_filename, title_lookup):'''


def apply_CAL(nb):
    rep(nb, 2, "    'extra_keys': [],", "    'extra_keys': [],\n    'num_acts': 8,                  # [CAL] 8 conversation act (Table I của paper)")
    rep(nb, 2, "\nset_seed(config.seed)", "\nconfig.extra_keys.append('acts')   # [CAL]\nset_seed(config.seed)")
    rep(nb, 3, "def load_dialogue_json(json_filename, title_lookup):", ACT_RULES_SRC)
    rep(nb, 3, "            'relations': relations,\n",
        "            'relations': relations,\n            'acts': [classify_conversation_act(sentences[i]) for i in range(1, n)],   # [CAL]\n")
    rep(nb, 3, "label_names = ['Supporting', 'Refuting', 'Other']",
        "from collections import Counter\n"
        "_ac = Counter(a for x in train_df['acts'] for a in x)\n"
        "print(f'--> [CAL] Act trên cạnh train: ' + ', '.join(f'{ACT_NAMES[k]}={_ac[k]}' for k in range(len(ACT_NAMES)))\n"
        "      + f' | gán được (≠Other): {100 * (1 - _ac[7] / max(sum(_ac.values()), 1)):.1f}%')\n"
        "label_names = ['Supporting', 'Refuting', 'Other']")
    rep(nb, 5, "        #EXTRA_INIT\n",
        "        self.cal = RGCN2(dim, num_relations=config.num_acts)   # [CAL] công thức (5)\n        self.n_extra += 1\n        #EXTRA_INIT\n")
    rep(nb, 5, "                #EXTRA_FORWARD\n",
        "                extras.append(self.cal(H, build_relational_adjacency(n, e, extra['acts'][d_id], self.config.num_acts, device)))\n"
        "                #EXTRA_FORWARD\n")


# ---------------------------------------------------------------- notebook
REF_ROWS = ("        {'Model': 'Relational Knowledge Fusion (bản gốc)', 'Accuracy': 63.68, 'Macro_F1': 60.89, 'F1_Supporting': 58.36, 'F1_Refuting': 52.14, 'F1_Other': 72.19},\n"
            "        {'Model': 'RKF + PaperLayers (C, chuẩn mới)', 'Accuracy': 65.37, 'Macro_F1': 63.06, 'F1_Supporting': 61.71, 'F1_Refuting': 55.09, 'F1_Other': 72.38},\n")


def build(name, tag, title, desc, steps):
    nb = copy.deepcopy(base)
    for f in steps:
        f(nb)
    for marker in ("        #EXTRA_INIT\n", "                #EXTRA_FORWARD\n"):
        rep(nb, 5, marker, "")
    put(nb, 0, f'# {title}\n\n{desc}\n\nMọi thứ khác giữ nguyên notebook gốc `relational-knowledge-fusion-with-stanceosaurus.ipynb` '
               '(seed 42, siêu tham số, biểu diễn, luật LRL, loss).\n\n---\n\n' + get(nb, 0))
    rep(nb, 2, "'best_model_path': './best_relational_fusion_stanceosaurus.pt'", f"'best_model_path': './best_rkf_{tag.lower()}_stanceosaurus.pt'")
    rep(nb, 8, "model_name = 'Relational Knowledge Fusion'", f"model_name = 'RKF + {tag}'")
    rep(nb, 8, "results_df.to_csv('stanceosaurus_p2_relational_fusion_results.csv', index=False)",
        f"results_df.to_csv('stanceosaurus_rkf_{tag.lower()}_results.csv', index=False)")
    rep(nb, 8, "        {'Model': 'SITPCL-FoT + Sparsemax (cứng)', 'Macro_F1': 36.98, 'F1_Supporting': 37.59, 'F1_Refuting': 32.91, 'F1_Other': 40.45},\n",
        "        {'Model': 'SITPCL-FoT + Sparsemax (cứng)', 'Macro_F1': 36.98, 'F1_Supporting': 37.59, 'F1_Refuting': 32.91, 'F1_Other': 40.45},\n" + REF_ROWS)
    path = f'D:/KLTN/notebooks/01_lrkf/{name}.ipynb'
    json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('wrote', path)


C_DESC = ('**Chuẩn so sánh: C (paper layers), Macro-F1 63.06.** C = bản gốc với CRL có σ ngoài cùng (công thức 3), '
          'LRL là RGCN 2 lớp (công thức 4), multi-hop theo công thức (6)–(7).')
if __name__ != '__main__':
    raise SystemExit  # chỉ import phần hàm
build('rkf-stance-D-paper-sil', 'PaperLayers+SIL', 'RKF + Paper Layers + SIL (thí nghiệm D — Stanceosaurus)',
      C_DESC + '\n\nD = C + **luồng SIL**: RGCN 2 lớp trên cạnh kiểu người nói (reply_other / reply_self / same_speaker / root_link), '
      'suy trực tiếp từ id người nói, phủ 100% cạnh. Multi-hop + classifier mở rộng lên 4 luồng.',
      [apply_C, apply_extra_frame, apply_SIL])
build('rkf-stance-E-paper-cal', 'PaperLayers+CAL', 'RKF + Paper Layers + CAL (thí nghiệm E — Stanceosaurus)',
      C_DESC + '\n\nE = C + **luồng CAL** (Conversation Act Layer, công thức 5 của paper): RGCN 2 lớp trên cạnh (i-1 → i) mang 1 trong 8 '
      'conversation act của Table I, gán bằng luật trên lượt hiện tại; cạnh không khớp luật nhận `Other`. Không dùng edge typer '
      '(thí nghiệm A cho thấy edge typer làm giảm kết quả).',
      [apply_C, apply_extra_frame, apply_CAL])
if len(sys.argv) > 1 and sys.argv[1] == 'all':
    build('rkf-stance-F-paper-sil-cal', 'PaperLayers+SIL+CAL', 'RKF + Paper Layers + SIL + CAL (Stanceosaurus)',
          C_DESC + '\n\nF = C + SIL + CAL (5 luồng).', [apply_C, apply_extra_frame, apply_SIL, apply_CAL])
