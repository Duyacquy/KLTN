"""Thí nghiệm C: từ notebook v1 Stanceosaurus, chỉ đổi các lớp CRL / LRL / multi-hop cho đúng công thức paper."""
import json, copy

SRC = 'D:/KLTN/notebooks/01_lrkf/relational-knowledge-fusion-with-stanceosaurus.ipynb'
OUT = 'D:/KLTN/notebooks/01_lrkf/rkf-stance-C-paperlayers.ipynb'
nb = copy.deepcopy(json.load(open(SRC, encoding='utf-8')))


def get(i):
    return ''.join(nb['cells'][i]['source'])


def put(i, s):
    lines = s.split('\n')
    nb['cells'][i]['source'] = [l + '\n' for l in lines[:-1]] + [lines[-1]]


def rep(i, old, new, n=1):
    s = get(i)
    assert s.count(old) == n, (i, s.count(old), old[:90])
    put(i, s.replace(old, new))


for c in nb['cells']:
    if c['cell_type'] == 'code':
        c['outputs'], c['execution_count'] = [], None

put(0, '# RKF + Paper Layers (thí nghiệm C — Stanceosaurus)\n\n'
       'Chỉ đổi **3 lớp cho đúng công thức của paper LLM-CRAN**, mọi thứ khác giữ nguyên notebook gốc '
       '`relational-knowledge-fusion-with-stanceosaurus.ipynb` (seed 42, siêu tham số, biểu diễn, luật, loss). '
       'So kết quả với bản gốc: Macro-F1 60.89, Acc 63.68.\n\n'
       '| Lớp | Bản gốc | Thí nghiệm C (theo paper) |\n|---|---|---|\n'
       '| CRL | GCN 2 lớp, **không** có σ ngoài cùng | Công thức (3): σ(Â σ(ÂHW₀) W₁) |\n'
       '| LRL | RGCN **1 lớp** | Công thức (4): RGCN **2 lớp** |\n'
       '| Multi-hop | Cổng σ(w·(H⊙h_xn)) với w học được | Công thức (6)–(7): c = H·h_xn, H ← λ·LN(σ(c⊙H)) + H, không có tham số chiếu |\n\n'
       '---\n\n' + get(0))

rep(2, "'best_model_path': './best_relational_fusion_stanceosaurus.pt'", "'best_model_path': './best_rkf_paperlayers_stanceosaurus.pt'")

# CRL: thêm σ ngoài cùng
rep(5, "        h = self.act(adj_norm @ self.w0(H))\n        h = adj_norm @ self.w1(h)\n        return h",
    "        h = self.act(adj_norm @ self.w0(H))\n        h = self.act(adj_norm @ self.w1(h))   # [THÍ NGHIỆM C] σ ngoài cùng như công thức (3)\n        return h", n=1)

# LRL: RGCN 2 lớp
rep(5, "class MultiHopAttentionFusion(nn.Module):", '''class RGCN2(nn.Module):
    """[THÍ NGHIỆM C] RGCN 2 lớp như công thức (4) của paper (xếp chồng 2 RGCNLayer)."""
    def __init__(self, dim, num_relations):
        super().__init__()
        self.l1 = RGCNLayer(dim, num_relations)
        self.l2 = RGCNLayer(dim, num_relations)

    def forward(self, H, rel_adj_list):
        return self.l2(self.l1(H, rel_adj_list), rel_adj_list)

class MultiHopAttentionFusion(nn.Module):''')
rep(5, "        self.lrl = RGCNLayer(dim, num_relations=config.num_relations_logical)",
    "        self.lrl = RGCN2(dim, num_relations=config.num_relations_logical)   # [THÍ NGHIỆM C]")

# Multi-hop: công thức (6)-(7)
rep(5, "        self.proj = nn.ModuleList([nn.Linear(dim, 1) for _ in range(3)])\n", "")
rep(5, "                scores = self.proj[k](Hk * anchor).squeeze(-1)        # (N,) — tương tác nhân với anchor\n"
       "                c = torch.sigmoid(scores).unsqueeze(-1)               # (N, 1)\n"
       "                update = self.norm(c * Hk)\n",
    "                # [THÍ NGHIỆM C] công thức (6)-(7): c = H·h_xn ; H <- λ·LN(σ(c ⊙ H)) + H\n"
    "                c = (Hk * anchor).sum(-1, keepdim=True)               # (N, 1)\n"
    "                update = self.norm(torch.sigmoid(c * Hk))\n")

rep(8, "model_name = 'Relational Knowledge Fusion'", "model_name = 'RKF + PaperLayers'")
rep(8, "results_df.to_csv('stanceosaurus_p2_relational_fusion_results.csv', index=False)",
    "results_df.to_csv('stanceosaurus_rkf_paperlayers_results.csv', index=False)")
rep(8, "        {'Model': 'SITPCL-FoT + Sparsemax (cứng)', 'Macro_F1': 36.98, 'F1_Supporting': 37.59, 'F1_Refuting': 32.91, 'F1_Other': 40.45},\n",
    "        {'Model': 'SITPCL-FoT + Sparsemax (cứng)', 'Macro_F1': 36.98, 'F1_Supporting': 37.59, 'F1_Refuting': 32.91, 'F1_Other': 40.45},\n"
    "        {'Model': 'Relational Knowledge Fusion (bản gốc)', 'Accuracy': 63.68, 'Macro_F1': 60.89, 'F1_Supporting': 58.36, 'F1_Refuting': 52.14, 'F1_Other': 72.19},\n")

json.dump(nb, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('wrote', OUT)
