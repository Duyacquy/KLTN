"""Sinh notebook LRKF THỐNG NHẤT + SCD cho Stanceosaurus (3 seed) — quyết định 2026-12-13.

Vấn đề: LRKF v1 dùng CÙNG kiến trúc trên 2 dataset nhưng KHÁC thiết kế mã hoá / loss / công thức huấn luyện
(ZS: prompt điền khuyết + người nói + vector [MASK] + CE + công thức SITPCL; Stance: "câu . Stance target: t" +
mean-pooling + focal có trọng số lớp + lr 2e-5, wd 0.01, warmup 10%, AMP, không clip). Không có quy tắc nào
giải thích vì sao dataset nào dùng cách nào -> thống nhất về MỘT công thức duy nhất = công thức của ZS-CSD.

Bản thống nhất cho Stanceosaurus = notebook LRKF v1 Stance, chỉ đổi những chỗ sau cho giống hệt ZS-CSD:
  - Mã hoá: prompt điền khuyết bản tiếng Anh (cùng bản dịch đã dùng cho SITPCL Stance), CÓ người nói,
    lấy vector tại <mask>; cắt PHẦN CÂU để prompt <= 128 token (không cắt khuôn/target/<mask>); padding động.
  - Loss: CrossEntropy thuần (bỏ focal + trọng số lớp).
  - Huấn luyện: batch 8 x tích luỹ 2, lr backbone 1e-5 / phần mới 1e-4, wd 1e-6, eps 1e-8, warmup 0,
    clip 1.0, FP32, tối đa 30 epoch, early stopping patience 3 (Macro-F1 dev).
Giữ nguyên: dữ liệu, đồ thị, luật quan hệ (tiếng Anh), LKL/CRL/LRL, multi-hop (p=3, λ=0.1), bộ phân loại, SCD.
Chỉ còn khác ZS ở phần BẮT BUỘC: backbone, ngôn ngữ của prompt và của luật từ nối, giới hạn 128 token của BERTweet.
ZS-CSD KHÔNG phải chạy lại: notebook scd-zscsd* đã đúng công thức này.

Chạy: python -X utf8 tools/nbgen/make_lrkf_unified.py
  -> notebooks/04_scd/scd-stance-unified-seed{42,1234,2025}.ipynb (dump: scd_dump_en_LRKFunified_seed{S}_p3.json)
"""
import json
import os
import random

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SRC = os.path.join(ROOT, 'notebooks', '01_lrkf', 'relational-knowledge-fusion-with-stanceosaurus.ipynb')
OUT = os.path.join(ROOT, 'notebooks', '04_scd')
HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [42, 1234, 2025]
PATIENCE = 3


def read(f):
    return open(os.path.join(HERE, f), encoding='utf-8').read().replace('\r\n', '\n')


def to_src(t):
    L = t.rstrip('\n').split('\n')
    return [l + '\n' for l in L[:-1]] + [L[-1]]


def src(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def sub1(text, a, b):
    n = text.count(a)
    if n != 1:
        raise ValueError(f'"{a[:70]}" khớp {n} lần (cần đúng 1)')
    return text.replace(a, b)


def code_cell(t):
    return dict(cell_type='code', execution_count=None, id='%08x' % random.getrandbits(32), metadata={}, outputs=[],
                source=to_src(t))


def md_cell(t):
    return dict(cell_type='markdown', id='%08x' % random.getrandbits(32), metadata={}, source=to_src(t))


MD = """# LRKF thống nhất + SCD — Stanceosaurus (seed {seed})

**Vì sao có notebook này.** LRKF v1 dùng cùng kiến trúc trên 2 dataset nhưng **khác thiết kế** ở mã hoá lượt nói, hàm loss và công thức huấn luyện, mà không có quy tắc nào giải thích dataset nào dùng cách nào. Bản **thống nhất** dùng **một công thức duy nhất cho cả 2 dataset** = công thức của ZS-CSD (notebook `scd-zscsd*` đã đúng công thức này nên **không phải chạy lại ZS**).

| | LRKF v1 Stance (cũ) | **LRKF thống nhất** (= ZS-CSD) |
|---|---|---|
| Mã hoá mỗi lượt | `câu . Stance target: t`, không có người nói | prompt điền khuyết: `<s> In the utterance " câu " , the stance of user {{người nói}} towards </s> t </s> is <mask> </s>` |
| Vector lượt | trung bình token (mean-pooling) | vector tại `<mask>` |
| Loss | Focal γ=2 + trọng số lớp | CrossEntropy thuần |
| Batch / lr backbone / lr phần mới | 8×4 / 2e-5 / 1e-4 | 8×2 / 1e-5 / 1e-4 |
| Weight decay / warmup / clip / AMP | 0.01 / 10% / không / có | 1e-6 / 0 / 1.0 / không (FP32) |
| Epoch tối đa / patience | 25 / 3 | 30 / 3 |

**Giữ nguyên:** dữ liệu và input (`*_conversations.json`), đồ thị reply, luật từ nối tiếng Anh, LKL/CRL/LRL, multi-hop (p=3, λ=0.1), bộ phân loại, cell SCD (giống hệt từng dòng với ZS-CSD).
**Chỉ khác ZS ở phần bắt buộc:** backbone `vinai/bertweet-base`, prompt dịch sang tiếng Anh (cùng bản dịch đã dùng cho SITPCL Stance), BERTweet tối đa 128 token nên **cắt phần câu** (không cắt khuôn prompt/target/`<mask>`).

**Kết quả cần lấy:** dòng kết quả test ở STEP 8, output cell SCD, và **tải file `scd_dump_en_LRKFunified_seed{seed}_p{pat}.json`** (tab Output) rồi đặt vào `results/scd_dump/`. Tổng hợp 3 seed: `python -X utf8 tools/scd_seeds.py`.

**Kaggle:** GPU, Internet ON, input = dataset `Stanceosaurus_reconstructed_dialogues`. Seed nằm ở STEP 2 (`SEED = {seed}`).
"""

CONFIG = """# ==============================================================================
# STEP 2: CẤU HÌNH — LRKF THỐNG NHẤT: CÙNG CÔNG THỨC HUẤN LUYỆN VỚI ZS-CSD (scd-zscsd*.ipynb)
# ==============================================================================
DEBUG_MODE = False
SEED = {seed}

config = Box({{
    'json_dir': JSON_DIR,
    'xlsx_dir': XLSX_DIR,
    'debug_mode': DEBUG_MODE,
    'debug_samples_per_class': 40,
    'model_name': 'vinai/bertweet-base',
    'num_classes': 3,
    'max_seq_len': 128,        # giới hạn vị trí của BERTweet: chỉ cắt PHẦN CÂU, không cắt khuôn prompt/target/<mask>
    # --- Công thức huấn luyện = ZS-CSD ---
    'batch_size': 8,
    'accum_steps': 2,          # effective batch 16 (= ZS-CSD)
    'learning_rate': 1e-5,     # lr backbone (= ZS-CSD bert_lr)
    'gnn_lr': 1e-4,            # lr CNN/GCN/RGCN/fusion/classifier (= ZS-CSD)
    'weight_decay': 1e-6,
    'adam_epsilon': 1e-8,
    'warmup_ratio': 0.0,       # = ZS-CSD warmup_steps 0
    'max_grad_norm': 1.0,
    'num_epochs': 1 if DEBUG_MODE else 30,
    'early_stop_patience': {pat},   # Dừng sớm nếu Dev Macro-F1 không cải thiện sau {pat} epoch liên tiếp
    'loss_type': 'ce',         # CrossEntropy thuần (= ZS-CSD), không focal / trọng số lớp
    'use_amp': False,          # FP32 (= ZS-CSD)
    # --- Kiến trúc (không đổi) ---
    'hidden_dim': 768,
    'cnn_kernel': 3,
    'num_relations_logical': 4,     # contrastive, causal, succession, summary
    'multihop_iters': 3,            # p=3 vòng (bài LLM-CRAN)
    'multihop_lambda': 0.1,         # λ=0.1 (bài LLM-CRAN)
    'use_evidence_injection': False,   # TẮT: chỉ dùng train/dev/test_conversations.json như mọi baseline
    'seed': SEED,
    'best_model_path': './best_lrkf_unified_stanceosaurus.pt'
}})
SCD_BASE = 'LRKF unified'   # tên mô hình nền trong bảng SCD và tên file dump

if config.use_evidence_injection and not config.xlsx_dir:
    print('⚠️ use_evidence_injection=True nhưng không tìm thấy Excel gốc — tự động TẮT lại để tránh lỗi.')
    config.use_evidence_injection = False

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(config.seed)
config.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'--> Thiết bị: {{config.device}} | LRKF THỐNG NHẤT | seed={{config.seed}} | Max Epochs: {{config.num_epochs}} '
      f'(early stop patience={{config.early_stop_patience}}) | Batch: {{config.batch_size}}x{{config.accum_steps}} | '
      f'lr {{config.learning_rate}}/{{config.gnn_lr}} | loss={{config.loss_type}} | AMP={{config.use_amp}}')
print(f'--> Multi-hop Attention: p={{config.multihop_iters}}, lambda={{config.multihop_lambda}}')
"""

TOKENIZE = """# ==============================================================================
# STEP 4: TOKENIZATION — prompt điền khuyết có người nói, lấy vector tại <mask> (CÙNG thiết kế với ZS-CSD)
#   ZS-CSD : [CLS]在话语"{câu}"中，用户{người nói}对[SEP]{target}[SEP]的立场为[MASK][SEP]
#   Stance : <s> In the utterance " {câu} " , the stance of user {người nói} towards </s> {target} </s> is <mask> </s>
#   (cùng bản dịch đã dùng cho SITPCL Stance). BERTweet tối đa 128 token -> cắt PHẦN CÂU, giữ nguyên phần còn lại.
#   Padding động theo lượt dài nhất batch (như ZS-CSD).
# ==============================================================================
tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=False)
MASK_ID, PAD_ID = tokenizer.mask_token_id, tokenizer.pad_token_id
_A, _C = tokenizer.tokenize('In the utterance "'), tokenizer.tokenize('is')
N_CUT = [0, 0]   # [số lượt bị cắt câu, tổng số lượt]

def prompt_ids(sen, spk, target):
    B = tokenizer.tokenize(f'" , the stance of user {spk} towards')
    T = tokenizer.tokenize(str(target))[:48]
    S = tokenizer.tokenize(str(sen))
    fixed = 1 + len(_A) + len(B) + 1 + len(T) + 1 + len(_C) + 2
    N_CUT[1] += 1
    if len(S) > config.max_seq_len - fixed:
        N_CUT[0] += 1
        S = S[:max(0, config.max_seq_len - fixed)]
    toks = ([tokenizer.bos_token] + _A + S + B + [tokenizer.sep_token] + T + [tokenizer.sep_token] + _C +
            [tokenizer.mask_token, tokenizer.eos_token])
    ids = tokenizer.convert_tokens_to_ids(toks)
    assert len(ids) <= config.max_seq_len and ids.count(MASK_ID) == 1
    return ids

class RelationalStanceDataset(Dataset):
    def __init__(self, df):
        self.data = []
        for item in df.to_dict('records'):   # mã hoá một lần (tokenizer chậm), giữ đúng thứ tự df
            ids = [prompt_ids(s, item['speakers'][j], item['target']) for j, s in enumerate(item['sentences'])]
            self.data.append({'ids': ids, 'mask_pos': [x.index(MASK_ID) for x in ids], 'edges': item['edges'],
                              'relations': item['relations'], 'label': int(item['label'])})

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def relational_collate_fn(batch):
    all_ids, mask_idx, dia_idx = [], [], []
    edges_list, relations_list, labels_list = [], [], []
    curr = 0
    for sample in batch:
        n = len(sample['ids'])
        dia_idx.append((curr, curr + n))
        curr += n
        all_ids.extend(sample['ids'])
        mask_idx.extend(sample['mask_pos'])
        edges_list.append(sample['edges'])
        relations_list.append(sample['relations'])
        labels_list.append(sample['label'])
    L = max(len(x) for x in all_ids)
    return {
        'input_ids': torch.tensor([x + [PAD_ID] * (L - len(x)) for x in all_ids], dtype=torch.long),
        'attention_mask': torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in all_ids], dtype=torch.long),
        'mask_indices': torch.tensor(mask_idx, dtype=torch.long),
        'dia_idx': dia_idx,
        'edges': edges_list,
        'relations': relations_list,
        'labels': torch.tensor(labels_list, dtype=torch.long)
    }

train_dataset = RelationalStanceDataset(train_df)
dev_dataset = RelationalStanceDataset(dev_df)
test_dataset = RelationalStanceDataset(test_df)
print(f'--> Lượt bị cắt phần câu để vừa 128 token: {N_CUT[0]}/{N_CUT[1]} ({100 * N_CUT[0] / max(N_CUT[1], 1):.1f}%)')

train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, collate_fn=relational_collate_fn)
dev_loader = DataLoader(dev_dataset, batch_size=config.batch_size, shuffle=False, collate_fn=relational_collate_fn)
test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, collate_fn=relational_collate_fn)
print('--> ✅ DataLoader sẵn sàng!')
"""

REFS = """    reference_rows = [   # TB 3 seed {42, 1234, 2025}, test, Macro-F1 (results/*_seeds_output.txt)
        {'Model': 'SITPCL (code gốc, TB 3 seed)', 'Macro_F1': 56.70, 'F1_Supporting': 55.59, 'F1_Refuting': 44.87, 'F1_Other': 69.62},
        {'Model': 'Stanceosaurus baseline (theo bài, TB 3 seed)', 'Macro_F1': 56.64, 'F1_Supporting': 57.99, 'F1_Refuting': 44.82, 'F1_Other': 67.12},
        {'Model': 'LRKF v1 Stance cũ (focal, mean-pool; TB 3 seed)', 'Macro_F1': 59.94, 'F1_Supporting': 59.69, 'F1_Refuting': 52.12, 'F1_Other': 68.02},
    ]"""


def build(seed):
    nb = json.load(open(SRC, encoding='utf-8'))
    C = [src(c) for c in nb['cells']]
    assert nb['cells'][0]['cell_type'] == 'markdown' and C[2].startswith('# ====') and 'STEP 2' in C[2]
    assert 'STEP 4' in C[4] and 'STEP 5' in C[5] and 'STEP 6' in C[6] and 'STEP 7' in C[7] and 'STEP 8' in C[8]

    # STEP 3: giữ người dùng toàn cục cho SCD (như make_scd.js)
    c3 = sub1(C[3], "            'label': int(s['label'])\n        })",
              "            'label': int(s['label']),\n"
              "            'scd_sentences': list(s['sentences']),   # [SCD] câu gốc (không chèn title) + mã người dùng toàn cục\n"
              "            'scd_users': list(s['raw_usernames'])\n        })")

    # STEP 5: chỉ đổi cách lấy vector lượt (<mask>) và loss (CE thuần); kiến trúc giữ nguyên từng dòng
    c5 = C[5]
    c5 = sub1(c5, "# STEP 5: KIẾN TRÚC — LKL (CNN) + CRL (GCN reply-chain) + LRL (RGCN discourse) + MULTI-HOP ATTENTION",
              "# STEP 5: KIẾN TRÚC — LKL (CNN) + CRL (GCN reply-chain) + LRL (RGCN discourse) + MULTI-HOP ATTENTION\n"
              "# LRKF thống nhất: kiến trúc giữ nguyên; chỉ đổi vector lượt = vị trí <mask> và loss = CrossEntropy thuần (= ZS-CSD)")
    c5 = sub1(c5, """class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weights=None):
        super().__init__()
        self.gamma, self.weights = gamma, weights

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weights, reduction='none')
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()

counts = [sum(train_df['label'] == c) for c in range(config.num_classes)]
class_weights = torch.tensor([1.0 / (max(c, 1) ** 0.5) for c in counts], dtype=torch.float).to(config.device)
class_weights = class_weights / class_weights.sum()

""", '')
    c5 = sub1(c5, "    def __init__(self, config, class_weights):", "    def __init__(self, config):")
    c5 = sub1(c5, "        self.focal_criterion = FocalLoss(gamma=config.focal_gamma, weights=class_weights)",
              "        self.criterion = nn.CrossEntropyLoss()   # CE thuần, không trọng số lớp (= ZS-CSD)")
    c5 = sub1(c5, """    def encode_sentence_vectors(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state  # (M, L, D)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)   # mean-pooling theo câu
        return pooled   # (M, D)""", """    def encode_sentence_vectors(self, input_ids, attention_mask, mask_indices):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state  # (M, L, D)
        return out[torch.arange(out.size(0), device=out.device), mask_indices]   # vector tại <mask> (= ZS-CSD)""")
    c5 = sub1(c5, "    def forward(self, input_ids, attention_mask, dia_idx, edges, relations, labels=None):\n"
                  "        all_H = self.encode_sentence_vectors(input_ids, attention_mask)  # (sum_n, D)",
              "    def forward(self, input_ids, attention_mask, mask_indices, dia_idx, edges, relations, labels=None):\n"
              "        all_H = self.encode_sentence_vectors(input_ids, attention_mask, mask_indices)  # (sum_n, D)")
    c5 = sub1(c5, "            loss = self.focal_criterion(logits, labels)", "            loss = self.criterion(logits, labels)")
    c5 = sub1(c5, "model = RelationalFusionModel(config, class_weights).to(config.device)",
              "model = RelationalFusionModel(config).to(config.device)")

    # STEP 6: thêm eps (= ZS-CSD); weight decay / warmup lấy từ config
    c6 = sub1(C[6], "], weight_decay=config.weight_decay)", "], weight_decay=config.weight_decay, eps=config.adam_epsilon)")

    # STEP 7: truyền vị trí <mask>; clip gradient 1.0 (= ZS-CSD)
    c7 = C[7]
    call_old = "attention_mask=attention_mask, dia_idx=batch['dia_idx'],"
    call_new = "attention_mask=attention_mask, mask_indices=batch['mask_indices'].to(config.device), dia_idx=batch['dia_idx'],"
    if c7.count(call_old) != 2:
        raise ValueError('STEP 7: cần đúng 2 lời gọi model')
    c7 = c7.replace(call_old, call_new)
    c7 = sub1(c7, "            scaler.step(optimizer)\n",
              "            scaler.unscale_(optimizer)\n"
              "            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)   # clip 1.0 (= ZS-CSD)\n"
              "            scaler.step(optimizer)\n")
    c7 = sub1(c7, "(BERTweet + LKL/CRL/LRL + Multi-hop Attention Fusion)", "(LRKF thống nhất: BERTweet + prompt <mask> + LKL/CRL/LRL + Multi-hop, CE)")

    # STEP 8: tên mô hình + bảng tham chiếu cập nhật (TB 3 seed)
    c8 = sub1(C[8], "model_name = 'Relational Knowledge Fusion'", "model_name = f'LRKF thống nhất (seed {config.seed})'")
    c8 = sub1(c8, "model_name += ' (P2, Ours)'\n", '')
    i0 = c8.index('    reference_rows = [')
    i1 = c8.index('    ]', i0) + len('    ]')
    c8 = c8[:i0] + REFS + c8[i1:]
    c8 = sub1(c8, "'stanceosaurus_p2_relational_fusion_results.csv'", "f'stanceosaurus_lrkf_unified_seed{config.seed}_results.csv'")
    c8 = sub1(c8, "'stanceosaurus_p2_final_comparison.csv'", "f'stanceosaurus_lrkf_unified_seed{config.seed}_comparison.csv'")

    # Adapter SCD: truyền vị trí <mask> khi lấy xác suất
    adapter = sub1(read('scd_adapter_stance.py'), "attention_mask=batch['attention_mask'].to(config.device),",
                   "attention_mask=batch['attention_mask'].to(config.device),\n"
                   "                              mask_indices=batch['mask_indices'].to(config.device),")

    cells = [md_cell(MD.format(seed=seed, pat=PATIENCE)), code_cell(C[1]), code_cell(CONFIG.format(seed=seed, pat=PATIENCE)),
             code_cell(c3), code_cell(TOKENIZE), code_cell(c5), code_cell(c6), code_cell(c7), code_cell(c8),
             code_cell(adapter), code_cell(read('scd_cell.py'))]
    nb['cells'] = cells
    out = os.path.join(OUT, f'scd-stance-unified-seed{seed}.ipynb')
    with open(out, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
        f.write('\n')
    print('wrote', os.path.relpath(out, ROOT))


if __name__ == '__main__':
    random.seed(20261213)
    for s in SEEDS:
        build(s)
