import json, sys

OUT = sys.argv[1] if len(sys.argv) > 1 else 'D:/KLTN/notebooks/01_lrkf/spark-pipeline.ipynb'
cells = []


def md(s):
    cells.append(('markdown', s.strip('\n')))


def code(s):
    cells.append(('code', s.strip('\n')))


md(r'''
# SPARK — Speaker- and Anchor-guided Relational Knowledge fusion

Một pipeline chung cho ZS-CSD và Stanceosaurus. SPARK là bản cải tiến (v2) của `relational-knowledge-fusion-with-zscsd.ipynb` / `-with-stanceosaurus.ipynb` (v1), bám theo **LLM-CRAN** (Niu et al., *MT²-CSD*, arXiv 2506.21053) nhưng **không dùng LLM** (miễn phí hoàn toàn). Đổi dataset bằng biến `DATASET` ở cell cấu hình.

## Vấn đề của v1
Bộ luật discourse marker cũ chỉ gán được nhãn thật cho **8,7% cạnh (ZS-CSD)** và **2,7% cạnh (Stanceosaurus)**; còn lại rơi vào nhánh mặc định `summary`. RGCN của LRL vì vậy gần như chỉ có một loại cạnh, tức là thành một GCN thứ hai trên cùng đồ thị. Luồng CAL thì bị bỏ hẳn.

## Thay đổi so với v1 và so với paper
| Thành phần | Paper (LLM-CRAN) | v1 | **SPARK (notebook này)** |
|---|---|---|---|
| KAM (gán quan hệ) | ChatGPT zero-shot | Luật marker, 3–9% cạnh có nhãn | **Weakly-supervised edge typing**: luật độ chính xác cao làm *anchor*, một bộ phân loại cạnh nhỏ trong mô hình học gán kiểu cho **mọi** cạnh (loss phụ trên cạnh có anchor + gradient từ loss stance qua straight-through). Cạnh có anchor dùng luôn nhãn luật |
| TRL (biểu diễn) | Nối cả hội thoại, target sau mỗi câu, mean-pool từng câu | Mỗi lượt mã hoá riêng | ZS-CSD: **nối cả hội thoại** như paper (target đặt 1 lần ở đầu, có id người nói), mean-pool từng lượt. Stanceosaurus: BERTweet chỉ nhận 128 token, nên mã hoá **từng lượt kèm lượt cha** + target, mean-pool phần lượt hiện tại |
| LKL | CNN 2 lớp, kernel 3 | Như paper | Như paper |
| CRL | GCN 2 lớp, σ(Âσ(ÂHW₀)W₁) | Thiếu σ ngoài cùng | Đúng công thức (3) |
| LRL | RGCN **2 lớp**, 4 quan hệ, chuẩn hoá 1/\|N_i^ζ\| | RGCN 1 lớp | **Đúng công thức (4)**: 2 lớp, 4 quan hệ (contrastive/succession/causal/summary), kiểu cạnh rời rạc, W₀ self-loop |
| CAL | RGCN 2 lớp, 8 conversation act | Bỏ | **Khôi phục đúng công thức (5)**, 8 act theo Table I của paper, kiểu cạnh lấy từ edge typing như LRL |
| SIL (mới) | — | — | RGCN 2 lớp trên cạnh **kiểu người nói**, suy ra trực tiếp từ dữ liệu, phủ 100%: trả lời người khác / tự nói tiếp / cùng người nói ở lượt xa / nối về lượt gốc |
| Multi-hop attention | Công thức (6)–(7): c = H·h_xn, p=3, λ=0.1 | Thêm lớp Linear tự đặt | **Đúng công thức (6)–(7)**, mỗi luồng một LayerNorm |

> **Lưu ý về multi-hop attention của paper:** theo đúng công thức (6)–(7), mỗi hàng của H được cập nhật độc lập (hàng i chỉ phụ thuộc c_i và h_i), và chỉ hàng cuối được đọc ra. Vì vậy bước này **không trộn thông tin giữa các lượt**; thông tin liên lượt đến từ CNN/GCN/RGCN. Notebook giữ nguyên như paper.

## Preset
| Preset | Luồng | Kiểu cạnh LRL/CAL | Trả lời câu hỏi |
|---|---|---|---|
| `full5` | LKL, CRL, LRL, CAL, SIL | học (anchor + classifier) | **Đề xuất chính** |
| `paper4` | LKL, CRL, LRL, CAL | học | Cấu hình 4 luồng của paper |
| `sil4` | LKL, CRL, LRL, SIL | học | SIL thay cho CAL |
| `full5_rules` / `paper4_rules` | như trên | **chỉ luật** (không anchor → nhãn mặc định) | Edge typing học được có hơn luật thuần không |
| `no_lkl`, `no_crl`, `no_lrl`, `no_cal`, `no_sil` | `full5` bỏ 1 luồng | học | Đóng góp của từng luồng |

### Bậc thang từ v1 (chẩn đoán vì sao `full5` thấp hơn v1)
Mọi preset dưới đây dùng biểu diễn v1 (`encoding='v1'`). `v1_repro` tái tạo v1 trong cùng code; mỗi preset còn lại chỉ thêm **một** thay đổi, nên chênh lệch so với `v1_repro` là đóng góp riêng của thay đổi đó.

| Preset | So với `v1_repro` |
|---|---|
| `v1_repro` | LKL, CRL, LRL như v1 (luật cũ, RGCN 1 lớp, multi-hop có cổng học, GELU, clip như v1). Phải xấp xỉ kết quả notebook v1 |
| `v1_anchors` | LRL dùng luật mới (anchor độ chính xác cao) thay luật cũ |
| `v1_learned` | LRL dùng edge typing học được + loss phụ |
| `v1_cal` | Thêm luồng CAL (edge typing học được) |
| `v1_sil` | Thêm luồng SIL (cạnh kiểu người nói) |
| `v1_sparkarch` | Thay các lớp v1 bằng lớp đúng công thức paper (CRL có σ ngoài, RGCN 2 lớp, multi-hop công thức (6)–(7)) |

Ablation biểu diễn: đặt `ENCODING = 'pair'` cho ZS-CSD để so mã hoá chung với mã hoá từng lượt.

**Seed:** một seed cố định, giống các baseline trên cùng dataset (ZS-CSD `1234`, Stanceosaurus `42`).

**Tối thiểu cho khoá luận:** `full5`, `paper4`, `full5_rules` trên cả 2 dataset; thêm các `no_*` nếu còn thời gian.

## Cách chạy trên Kaggle
1. Add Input: dataset ZS-CSD (`train_data.json`…) và/hoặc Stanceosaurus reconstructed (`train_conversations.json`…).
2. Bật GPU + Internet (tải backbone).
3. Chạy thử với `DEBUG = True`, sau đó đặt `DEBUG = False`, chọn `DATASET`, `PRESET` rồi Save & Run All.
4. Cell cuối in bảng kết quả test: F1 từng nhãn, Macro-F1 tổng, Accuracy. File phụ ở `/kaggle/working/`: `results_….json`, `preds_….csv`, `typing_audit_….csv`.

Siêu tham số huấn luyện (lr, batch, số epoch, patience, loss) giữ **giống hệt v1 của từng dataset**, để khác biệt v1 → v2 chỉ đến từ kiến trúc và biểu diễn.
''')

code(r'''
!pip install -q transformers scikit-learn

import os, re, glob, json, math, random
from collections import Counter
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score
from tqdm.auto import tqdm
''')

code(r'''
DATASET = 'zscsd'      # 'zscsd' | 'stance'
PRESET = 'full5'       # xem bảng preset ở đầu notebook
DEBUG = True         # True: chạy thử vài chục mẫu, 1 epoch
ENCODING = None        # None = mặc định theo dataset; 'joint' / 'pair' / 'v1' (biểu diễn y hệt notebook v1)

DATASET_CFG = {
    'zscsd': dict(files=('train_data.json', 'dev_data.json', 'test_data.json'),
                  backbone='hfl/chinese-roberta-wwm-ext', lang='zh', encoding='joint', max_len=512, seed=1234,
                  label_names=['Favor', 'Against', 'Neutral'],
                  batch_size=8, accum_steps=2, bert_lr=1e-5, head_lr=1e-4, weight_decay=1e-6,
                  max_epochs=30, patience=5, warmup_ratio=0.0, loss='ce', v1_clip=1.0),
    'stance': dict(files=('train_conversations.json', 'dev_conversations.json', 'test_conversations.json'),
                   backbone='vinai/bertweet-base', lang='en', encoding='pair', max_len=128, seed=42,
                   label_names=['Supporting', 'Refuting', 'Other'],
                   batch_size=8, accum_steps=4, bert_lr=2e-5, head_lr=1e-4, weight_decay=0.01,
                   max_epochs=25, patience=4, warmup_ratio=0.1, loss='focal', v1_clip=None),
}
COMMON = dict(cnn_kernel=3, rgcn_layers=2, multihop_p=3, multihop_lambda=0.1, dropout=0.2,
              typing_hidden=256, aux_weight=0.2, anchor_override=True,
              max_target_tokens=32, min_turn_tokens=8, min_parent_tokens=24,
              focal_gamma=2.0, max_grad_norm=1.0, num_classes=3)

ALL_STREAMS = ['LKL', 'CRL', 'LRL', 'CAL', 'SIL']
PRESETS = {
    'full5':        dict(streams=ALL_STREAMS, typing='learned'),
    'paper4':       dict(streams=['LKL', 'CRL', 'LRL', 'CAL'], typing='learned'),
    'sil4':         dict(streams=['LKL', 'CRL', 'LRL', 'SIL'], typing='learned'),
    'full5_rules':  dict(streams=ALL_STREAMS, typing='rules'),
    'paper4_rules': dict(streams=['LKL', 'CRL', 'LRL', 'CAL'], typing='rules'),
}
for _s in ALL_STREAMS:
    PRESETS[f'no_{_s.lower()}'] = dict(streams=[x for x in ALL_STREAMS if x != _s], typing='learned')

# Bậc thang từ v1: tái tạo v1 trong cùng code, rồi mỗi preset chỉ thêm MỘT thay đổi so với v1_repro.
_V1 = dict(streams=['LKL', 'CRL', 'LRL'], typing='v1rules', arch='v1', encoding='v1', aux_weight=0.0, clip='v1')
PRESETS.update({
    'v1_repro':      _V1,                                                              # phải ≈ kết quả notebook v1
    'v1_anchors':    {**_V1, 'typing': 'rules'},                                       # luật mới thay luật cũ
    'v1_learned':    {**_V1, 'typing': 'learned', 'aux_weight': 0.2},                  # edge typing học được
    'v1_cal':        {**_V1, 'streams': ['LKL', 'CRL', 'LRL', 'CAL'], 'typing': 'learned', 'aux_weight': 0.2},
    'v1_sil':        {**_V1, 'streams': ['LKL', 'CRL', 'LRL', 'SIL']},                 # thêm luồng người nói
    'v1_sparkarch':  {**_V1, 'arch': 'spark', 'clip': 1.0},                            # lớp theo đúng công thức paper
})

C = SimpleNamespace(**{'dataset': DATASET, 'preset': PRESET, 'debug': DEBUG, 'arch': 'spark', 'clip': 1.0,
                       **COMMON, **DATASET_CFG[DATASET], **PRESETS[PRESET]})
C.max_grad_norm = C.v1_clip if C.clip == 'v1' else C.clip
if ENCODING:
    C.encoding = ENCODING
if C.encoding == 'pair':
    C.max_len = min(C.max_len, 256)
if DEBUG:
    C.max_epochs = 1
C.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
C.use_amp = C.device.type == 'cuda'
C.out_dir = '/kaggle/working' if os.path.isdir('/kaggle/working') else './results'
os.makedirs(C.out_dir, exist_ok=True)
print(f'{DATASET} | preset={PRESET} {C.streams} typing={C.typing} arch={C.arch} clip={C.max_grad_norm} | '
      f'encoding={C.encoding} max_len={C.max_len} | '
      f'device={C.device} | debug={DEBUG} | seed={C.seed}')
''')

md(r'''
## Anchor (luật độ chính xác cao) — thay cho KAM

Luật chỉ dùng làm **tín hiệu giám sát yếu**, nên ưu tiên độ chính xác hơn độ phủ: marker logic phải đứng **đầu một mệnh đề** (sau khi bỏ `@USER`/`HTTPURL`); các từ quá mơ hồ ("and", "so", "this", "就是", "却"…) bị loại. Cạnh không khớp luật nào sẽ do bộ phân loại cạnh gán kiểu.

Hai danh sách nhãn theo đúng Table I của paper:
- Logical relations: contrastive, succession, causal, summary
- Conversation acts: Summarize, Suggestion, Disagreement, Agreement, Refusal, Question, Clarification, Other (`Other` không có luật, chỉ được học)
''')

code(r'''
LOGICAL = ['contrastive', 'succession', 'causal', 'summary']
ACTS = ['Summarize', 'Suggestion', 'Disagreement', 'Agreement', 'Refusal', 'Question', 'Clarification', 'Other']
LOGICAL_FALLBACK, ACT_FALLBACK = LOGICAL.index('summary'), ACTS.index('Other')

ZH_SUMMARY = ['总之', '总而言之', '综上', '说到底', '归根结底', '总的来说', '说白了', '一句话', '简而言之']
EN_SUMMARY = ['in short', 'overall', 'in summary', 'tldr', 'tl dr', 'bottom line', 'in conclusion',
              'long story short', 'in other words', 'basically', 'to sum up']

# (tên, marker phải đứng đầu mệnh đề, marker xuất hiện ở bất kỳ đâu) — xét theo thứ tự ưu tiên
LOGICAL_RULES = {
    'zh': [
        ('summary', ZH_SUMMARY, []),
        ('contrastive', ['但是', '但', '不过', '可是', '然而', '虽然', '尽管', '只是'], []),
        ('causal', ['因为', '所以', '由于', '因此', '既然', '难怪', '怪不得', '因而', '以至于'], []),
        ('succession', ['然后', '接着', '首先', '其次', '最后', '而且', '并且', '另外', '此外', '况且', '再说', '再者'], []),
    ],
    'en': [
        ('summary', EN_SUMMARY, []),
        ('contrastive', ['but', 'however', 'although', 'though', 'yet', 'nevertheless', 'whereas',
                         'on the other hand', 'even so'], []),
        ('causal', ['because', 'since', 'therefore', 'thus', 'hence', "that's why", 'which is why',
                    'as a result', 'cause', 'bc'], []),
        ('succession', ['then', 'next', 'after that', 'first', 'firstly', 'secondly', 'finally', 'also',
                        'besides', 'moreover', 'furthermore', 'additionally', 'plus'], []),
    ],
}
ACT_RULES = {
    'zh': [
        ('Clarification', [], ['我的意思是', '我是说', '也就是说', '我说的是', '意思是', '准确地说', '我指的是', '我没说']),
        ('Summarize', ZH_SUMMARY, []),
        ('Refusal', ['不要', '不用', '算了', '拒绝'], ['我拒绝', '不需要', '没兴趣', '不想听']),
        ('Disagreement', ['不对', '错了', '胡说', '瞎说', '放屁', '扯淡', '并不是', '才不是', '不是这样'],
                         ['不同意', '不认同', '你错了', '胡说八道', '一派胡言']),
        ('Agreement', ['对啊', '对的', '对呀', '是的', '没错', '确实', '同意', '赞同', '说得对', '说的对'],
                      ['同意', '赞同', '说得对', '说的对', '有道理', '没毛病', '支持你', '+1']),
        ('Suggestion', ['建议', '最好', '不如', '希望', '应该'], ['你应该', '我们应该', '最好还是']),
        ('Question', ['为什么', '凭什么', '难道', '怎么'], ['？', '?', '吗']),
    ],
    'en': [
        ('Clarification', [], ['i mean', 'i meant', 'to clarify', 'what i said', 'i was saying', "i'm saying",
                               'my point is', "i'm not saying", 'i never said', "i didn't say"]),
        ('Summarize', EN_SUMMARY, []),
        ('Refusal', ['no thanks', 'no thank you'], ['i refuse', "i won't", 'i will not', 'not interested',
                                                    "i'm not going to"]),
        ('Disagreement', ['no', 'nope', 'wrong', 'false', 'nonsense'],
                         ['disagree', 'not true', "that's false", 'bullshit', "you're wrong", 'you are wrong',
                          'incorrect', 'misleading', "that's a lie", "you're lying", 'you are lying', 'debunked']),
        ('Agreement', ['yes', 'yep', 'yeah', 'exactly', 'agreed', 'absolutely', 'true', 'indeed'],
                      ['i agree', 'well said', 'so true', "that's right", "you're right", 'good point',
                       'fair point', 'true that']),
        ('Suggestion', ['maybe you', 'how about', 'why not', "let's", 'try'],
                       ['you should', 'we should', 'i suggest', 'i recommend', 'you need to', 'you might want']),
        ('Question', ['why', 'how', 'what', 'who', 'where', 'when', 'is it', 'are you', 'do you', 'does',
                      'did', 'can you', 'is this', 'is that'], ['?']),
    ],
}

_SPLIT = {'zh': r'[，,。.！!？?；;：:\n…~～、\s]+', 'en': r'[.!?;:,\n]+'}


def _normalize(text, lang):
    t = text.lower().replace('’', "'").replace('tl;dr', 'tldr')
    if lang == 'en':
        t = re.sub(r'@user|httpurl', ' ', t)
    clauses = [c.strip() for c in re.split(_SPLIT[lang], t) if c.strip()]
    return t, clauses


def _match(t, clauses, starts, anys, lang):
    if lang == 'zh':
        return any(c.startswith(m) for c in clauses for m in starts) or any(m in t for m in anys)
    if starts:
        pat = re.compile(r'(?:%s)\b' % '|'.join(map(re.escape, starts)))
        if any(pat.match(c) for c in clauses):
            return True
    words = [m for m in anys if m != '?']
    if '?' in anys and '?' in t:
        return True
    return bool(words) and re.search(r'(?<!\w)(?:%s)(?!\w)' % '|'.join(map(re.escape, words)), t) is not None


# Luật marker cũ của v1 (giữ nguyên), chỉ dùng cho typing='v1rules'.
V1_MARKERS = {
    'zh': [('contrastive', ['但是', '不过', '虽然', '然而', '尽管', '可是', '却']),
           ('causal', ['因为', '所以', '由于', '因此', '以致', '故而']),
           ('succession', ['然后', '接着', '首先', '其次', '最后', '同时', '而且', '并且', '还有'])],
    'en': [('contrastive', ['but', 'however', 'although', 'though', 'yet', 'nevertheless', 'on the other hand', 'despite']),
           ('causal', ['because', 'since', 'as a result', 'due to', 'therefore', 'so that', 'thus']),
           ('succession', ['then', 'next', 'after that', 'first', 'second', 'finally', 'meanwhile', 'also', 'and'])],
}


def v1_relation(text, lang):
    t = (text or '').strip()
    if lang == 'zh':
        hit = lambda name, m: m in t[:12]
    else:
        t = t.lower()
        fw = ' '.join(t.split()[:4])
        hit = lambda name, m: t.startswith(m) or (name != 'succession' and f' {m} ' in fw)
    for name, ms in V1_MARKERS[lang]:
        if any(hit(name, m) for m in ms):
            return LOGICAL.index(name)
    return LOGICAL.index('summary')


def anchor_labels(text, lang):
    t, cl = _normalize(text, lang)
    rel = next((LOGICAL.index(n) for n, s, a in LOGICAL_RULES[lang] if _match(t, cl, s, a, lang)), -100)
    act = next((ACTS.index(n) for n, s, a in ACT_RULES[lang] if _match(t, cl, s, a, lang)), -100)
    return rel, act
''')

code(r'''
def find_file(fname):
    for pat in (f'/kaggle/input/**/{fname}', f'./**/{fname}', f'D:/KLTN/**/{fname}'):
        hits = glob.glob(pat, recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(f'Không tìm thấy {fname} — kiểm tra lại tab Input.')


def load_split(fname):
    raw = json.load(open(find_file(fname), encoding='utf-8'))
    out = []
    for d in raw:
        sents = [str(s) for s in d['sentences']]
        anchors = [anchor_labels(s, C.lang) for s in sents]
        out.append(dict(id=d['id'], target=str(d['target']).strip(),
                        target_type=str(d.get('target_type', 'c')).lower().strip(),
                        sentences=sents, speakers=[int(s) for s in d['speakers']], label=int(d['label']),
                        rel_anchor=[a[0] for a in anchors], act_anchor=[a[1] for a in anchors],
                        rel_v1=[v1_relation(x, C.lang) for x in sents]))
    return out


def stratified(data, k, seed=0):
    rng, out = random.Random(seed), []
    for c in sorted({d['label'] for d in data}):
        items = [d for d in data if d['label'] == c]
        rng.shuffle(items)
        out += items[:k]
    return out


train_data, dev_data, test_data = (load_split(f) for f in C.files)
if C.debug:
    train_data, dev_data, test_data = stratified(train_data, 40), stratified(dev_data, 15), stratified(test_data, 15)
print(f'Train={len(train_data)} | Dev={len(dev_data)} | Test={len(test_data)}')


def unique_edges(data):
    return {(d['sentences'][i - 1], d['sentences'][i]): (d['rel_anchor'][i], d['act_anchor'][i])
            for d in data for i in range(1, len(d['sentences']))}


rows = []
for name, data in (('train', train_data), ('dev', dev_data), ('test', test_data)):
    e = unique_edges(data)
    n = max(len(e), 1)
    rel, act = Counter(v[0] for v in e.values()), Counter(v[1] for v in e.values())
    rows.append({'split': name, 'unique_edges': len(e),
                 'logical_anchored_%': round(100 * (n - rel[-100]) / n, 1),
                 'act_anchored_%': round(100 * (n - act[-100]) / n, 1),
                 **{f'L:{LOGICAL[k]}': rel[k] for k in range(len(LOGICAL))},
                 **{f'A:{ACTS[k]}': act[k] for k in range(len(ACTS) - 1)}})
print('Độ phủ anchor (trên cạnh không trùng lặp):')
display(pd.DataFrame(rows).set_index('split'))

audit = [(p, c, LOGICAL[r] if r >= 0 else '', ACTS[a] if a >= 0 else '')
         for (p, c), (r, a) in unique_edges(train_data).items() if r >= 0 or a >= 0]
random.Random(0).shuffle(audit)
pd.DataFrame(audit[:200], columns=['prev', 'curr', 'rule_logical', 'rule_act']).assign(
    logical_ok='', act_ok='').to_csv(f'{C.out_dir}/anchor_audit_{DATASET}.csv', index=False, encoding='utf-8-sig')
print(f'Đã xuất 200 anchor ngẫu nhiên để kiểm tra tay độ chính xác: {C.out_dir}/anchor_audit_{DATASET}.csv')
''')

md(r'''
## Text Representation Layer

- **`joint`** (mặc định cho ZS-CSD, giống paper): `[CLS] target [SEP] 用户0：x1 [SEP] 用户1：x2 [SEP] … [SEP]`, vector mỗi lượt = trung bình token của lượt đó. Khi quá dài: mỗi lượt giữ tối thiểu 8 token, phần còn lại ưu tiên từ lượt cuối ngược về lượt đầu.
- **`pair`** (mặc định cho Stanceosaurus): mỗi lượt là một chuỗi `<s> target </s> lượt cha </s> user k : lượt hiện tại </s>`, vector = trung bình token của lượt hiện tại. Lượt hiện tại được ưu tiên giữ nguyên, lượt cha giữ tối thiểu 24 token.
''')

code(r'''
tokenizer = AutoTokenizer.from_pretrained(C.backbone, use_fast=(C.lang == 'zh'))


class TurnEncoder:
    def __init__(self, tok):
        self.tok, self.cache = tok, {}
        self.cls, self.sep = tok.cls_token_id, tok.sep_token_id

    def ids(self, text):
        if text not in self.cache:
            self.cache[text] = self.tok(text, add_special_tokens=False)['input_ids']
        return self.cache[text]

    def tag(self, s):
        return self.ids(f'用户{s}：' if C.lang == 'zh' else f'user {s} :')

    def encode(self, d):
        tgt = self.ids(d['target'])[:C.max_target_tokens]
        tags = [self.tag(s) for s in d['speakers']]
        if C.encoding == 'v1':
            return self._v1(d)
        conts = [self.ids(x) for x in d['sentences']]
        return self._joint(tgt, tags, conts) if C.encoding == 'joint' else self._pair(tgt, tags, conts)

    def _v1(self, d):
        # Tái hiện đúng biểu diễn của notebook v1 từng dataset.
        seqs, spans = [], []
        for i, (sen, spk) in enumerate(zip(d['sentences'], d['speakers'])):
            if C.lang == 'zh':
                prompt = f'[CLS]在话语"{sen}"中，用户{spk}对[SEP]{d["target"]}[SEP]的立场为[MASK][SEP]'
                ids = self.tok.convert_tokens_to_ids(self.tok.tokenize(prompt))
                if len(ids) > C.max_len:
                    ids = ids[:1] + ids[len(ids) - C.max_len + 1:]
                m = ids.index(self.tok.mask_token_id) if self.tok.mask_token_id in ids else max(len(ids) - 2, 0)
                spans.append((i, m, m + 1))
            else:
                ids = self.tok(f'{sen} . Stance target: {d["target"]}', max_length=C.max_len, truncation=True)['input_ids']
                spans.append((i, 0, len(ids)))
            seqs.append(ids)
        return {'seqs': seqs, 'spans': spans}

    def _joint(self, tgt, tags, conts):
        n = len(conts)
        budget = C.max_len - 2 - len(tgt) - n - sum(map(len, tags))
        floor = min(C.min_turn_tokens, max(budget // n, 1))
        alloc = [min(len(c), floor) for c in conts]
        left = budget - sum(alloc)
        for i in reversed(range(n)):
            extra = max(min(len(conts[i]) - alloc[i], left), 0)
            alloc[i] += extra
            left -= extra
        seq, spans = [self.cls] + tgt + [self.sep], []
        for i in range(n):
            seq += tags[i]
            start = len(seq)
            seq += conts[i][:alloc[i]]
            spans.append((0, start if len(seq) > start else start - len(tags[i]), len(seq)))
            seq.append(self.sep)
        return {'seqs': [seq[:C.max_len]], 'spans': spans}

    def _pair(self, tgt, tags, conts):
        seqs, spans = [], []
        for i in range(len(conts)):
            parent = tags[i - 1] + conts[i - 1] if i > 0 else []
            budget = C.max_len - 4 - len(tgt) - len(tags[i])
            cur_len = min(len(conts[i]), budget - min(len(parent), C.min_parent_tokens))
            par_len = min(len(parent), budget - cur_len)
            seq = [self.cls] + tgt + [self.sep] + parent[:par_len] + [self.sep] + tags[i]
            start = len(seq)
            seq += conts[i][:cur_len]
            spans.append((i, start if len(seq) > start else start - len(tags[i]), len(seq)))
            seqs.append(seq + [self.sep])
        return {'seqs': seqs, 'spans': spans}


trl = TurnEncoder(tokenizer)
for data in (train_data, dev_data, test_data):
    for d in tqdm(data, desc='encode'):
        d.update(trl.encode(d))
lens = [len(s) for d in train_data for s in d['seqs']]
print(f'Độ dài chuỗi train: mean={np.mean(lens):.0f}, max={max(lens)}, '
      f'chạm max_len={100 * np.mean([l >= C.max_len for l in lens]):.1f}%')


def collate(batch):
    seqs, node_seq, starts, ends, node_b, node_i = [], [], [], [], [], []
    for b, ex in enumerate(batch):
        base = len(seqs)
        seqs += ex['seqs']
        for i, (si, s, e) in enumerate(ex['spans']):
            node_seq.append(base + si); starts.append(s); ends.append(e); node_b.append(b); node_i.append(i)
    L = max(map(len, seqs))
    input_ids = torch.full((len(seqs), L), tokenizer.pad_token_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), L), dtype=torch.long)
    for k, s in enumerate(seqs):
        input_ids[k, :len(s)] = torch.tensor(s)
        attn[k, :len(s)] = 1
    pos = torch.arange(L)
    tok_w = ((pos[None] >= torch.tensor(starts)[:, None]) & (pos[None] < torch.tensor(ends)[:, None])).float()

    B, N = len(batch), max(len(ex['sentences']) for ex in batch)
    node_mask = torch.zeros(B, N, dtype=torch.bool)
    crl_adj = torch.zeros(B, N, N)
    sil_adj = torch.zeros(B, 4, N, N)
    rel_anchor = torch.full((B, N), -100, dtype=torch.long)
    act_anchor = torch.full((B, N), -100, dtype=torch.long)
    rel_v1 = torch.full((B, N), LOGICAL_FALLBACK, dtype=torch.long)
    for b, ex in enumerate(batch):
        n, spk = len(ex['sentences']), ex['speakers']
        node_mask[b, :n] = True
        A = torch.eye(n)
        for i in range(1, n):
            A[i, i - 1] = A[i - 1, i] = 1
            t = 1 if spk[i] == spk[i - 1] else 0
            sil_adj[b, t, i, i - 1] = sil_adj[b, t, i - 1, i] = 1
            for j in range(i - 1):
                if spk[j] == spk[i]:
                    sil_adj[b, 2, i, j] = sil_adj[b, 2, j, i] = 1
            if i >= 2:
                sil_adj[b, 3, i, 0] = sil_adj[b, 3, 0, i] = 1
            rel_anchor[b, i], act_anchor[b, i], rel_v1[b, i] = ex['rel_anchor'][i], ex['act_anchor'][i], ex['rel_v1'][i]
        dinv = A.sum(1).pow(-0.5)
        crl_adj[b, :n, :n] = dinv[:, None] * A * dinv[None]
    return {'input_ids': input_ids, 'attention_mask': attn, 'node_seq': torch.tensor(node_seq), 'tok_w': tok_w,
            'node_b': torch.tensor(node_b), 'node_i': torch.tensor(node_i), 'node_mask': node_mask,
            'last': node_mask.sum(1) - 1, 'crl_adj': crl_adj, 'sil_adj': sil_adj,
            'rel_anchor': rel_anchor, 'act_anchor': act_anchor, 'rel_v1': rel_v1,
            'labels': torch.tensor([ex['label'] for ex in batch]),
            'ids': [ex['id'] for ex in batch], 'target_types': [ex['target_type'] for ex in batch]}
''')

md(r'''
## Kiến trúc (MKIAN)

Luồng LRL và CAL dùng **edge typing**: với mỗi cạnh (x_{i-1} → x_i), một MLP nhỏ nhận `[h_i; h_{i-1}; h_i⊙h_{i-1}; |h_i−h_{i-1}|]` và dự đoán kiểu cạnh. Kiểu cạnh **rời rạc** (one-hot) ở chiều forward, nên RGCN chạy đúng công thức (4)/(5) của paper. Gradient từ loss stance đi ngược về bộ phân loại qua straight-through. Cạnh có anchor dùng nhãn luật (`anchor_override`), đồng thời làm nhãn cho loss phụ của bộ phân loại.
''')

code(r'''
class LKL(nn.Module):
    def __init__(self, D, k):
        super().__init__()
        self.conv1 = nn.Conv1d(D, D, k, padding=k // 2)
        self.conv2 = nn.Conv1d(D, D, k, padding=k // 2)

    def forward(self, H, m):
        x = F.relu(self.conv1(H.transpose(1, 2))).transpose(1, 2) * m
        return self.conv2(x.transpose(1, 2)).transpose(1, 2) * m


class CRL(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.w0, self.w1 = nn.Linear(D, D), nn.Linear(D, D)

    def forward(self, H, A, m):
        h = F.relu(A @ self.w0(H))
        return F.relu(A @ self.w1(h)) * m


class RGCN(nn.Module):
    """Công thức (4)/(5) của paper: h_i' = σ(Σ_ζ Σ_{j∈N_i^ζ} 1/|N_i^ζ| W_ζ h_j + W_0 h_i), xếp chồng `layers` lớp."""
    def __init__(self, D, R, layers):
        super().__init__()
        self.W = nn.ParameterList([nn.Parameter(torch.empty(R, D, D)) for _ in range(layers)])
        self.W0 = nn.ModuleList([nn.Linear(D, D) for _ in range(layers)])
        for W in self.W:
            for r in range(R):
                nn.init.xavier_uniform_(W.data[r])

    def forward(self, H, A, m):
        # Bậc chuẩn hoá tách khỏi đồ thị tính gradient để gradient straight-through tới kiểu cạnh không bị triệt tiêu.
        An = A / A.detach().sum(-1, keepdim=True).clamp(min=1.0)
        h = H
        for W, W0 in zip(self.W, self.W0):
            hW = torch.einsum('bjd,rde->brje', h, W)
            h = F.relu((An @ hW).sum(1) + W0(h)) * m
        return h


class MultiHop(nn.Module):
    """Công thức (6)-(7): c = H·h_xn, H ← λ·LN(σ(c ⊙ H)) + H, lặp p lần, đọc hàng của lượt cuối."""
    def __init__(self, D, K, p, lam):
        super().__init__()
        self.ln = nn.ModuleList([nn.LayerNorm(D) for _ in range(K)])
        self.p, self.lam = p, lam

    def forward(self, streams, last):
        b, outs = torch.arange(last.size(0), device=last.device), []
        for k, Hk in enumerate(streams):
            for _ in range(self.p):
                c = torch.einsum('bnd,bd->bn', Hk, Hk[b, last]).unsqueeze(-1)
                Hk = self.lam * self.ln[k](torch.sigmoid(c * Hk)) + Hk
            outs.append(Hk[b, last])
        return torch.cat(outs, -1)


class LKLv1(nn.Module):
    """Như v1: GELU giữa 2 lớp conv."""
    def __init__(self, D, k):
        super().__init__()
        self.conv1 = nn.Conv1d(D, D, k, padding=k // 2)
        self.conv2 = nn.Conv1d(D, D, k, padding=k // 2)

    def forward(self, H, m):
        x = F.gelu(self.conv1(H.transpose(1, 2))).transpose(1, 2) * m
        return self.conv2(x.transpose(1, 2)).transpose(1, 2) * m


class CRLv1(nn.Module):
    """Như v1: GELU ở giữa, không có σ ngoài cùng."""
    def __init__(self, D):
        super().__init__()
        self.w0, self.w1 = nn.Linear(D, D), nn.Linear(D, D)

    def forward(self, H, A, m):
        return (A @ self.w1(F.gelu(A @ self.w0(H)))) * m


class RGCNv1(nn.Module):
    """Như v1: 1 lớp, GELU(W_self h_i + Σ_r W_r (Â_r H)_i)."""
    def __init__(self, D, R):
        super().__init__()
        self.w_rel = nn.ModuleList([nn.Linear(D, D) for _ in range(R)])
        self.w_self = nn.Linear(D, D)

    def forward(self, H, A, m):
        An = A / A.detach().sum(-1, keepdim=True).clamp(min=1.0)
        out = self.w_self(H)
        for r, w in enumerate(self.w_rel):
            out = out + w(An[:, r] @ H)
        return F.gelu(out) * m


class MultiHopV1(nn.Module):
    """Như v1: cổng vô hướng σ(w·(H⊙h_xn)) học được, một LayerNorm dùng chung."""
    def __init__(self, D, K, p, lam):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.proj = nn.ModuleList([nn.Linear(D, 1) for _ in range(K)])
        self.p, self.lam = p, lam

    def forward(self, streams, last):
        b, outs = torch.arange(last.size(0), device=last.device), []
        for k, Hk in enumerate(streams):
            for _ in range(self.p):
                c = torch.sigmoid(self.proj[k](Hk * Hk[b, last].unsqueeze(1)))
                Hk = Hk + self.lam * self.norm(c * Hk)
            outs.append(Hk[b, last])
        return torch.cat(outs, -1)


class EdgeTyper(nn.Module):
    def __init__(self, D, R, hidden):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(4 * D, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, R))

    def forward(self, H):
        Hp = torch.cat([torch.zeros_like(H[:, :1]), H[:, :-1]], 1)
        return self.mlp(torch.cat([H, Hp, H * Hp, (H - Hp).abs()], -1))   # hàng i = cạnh (i-1 → i)


def typed_adjacency(onehot, edge_mask):
    v = (onehot * edge_mask.unsqueeze(-1)).permute(0, 2, 1)[..., 1:]
    sub = torch.diag_embed(v, offset=-1)
    return sub + sub.transpose(-1, -2)


def anchor_class_weights(key, R):
    # Anchor lệch lớp mạnh (vd Question ~1/3 act anchor); không cân bằng thì bộ phân loại dễ gán một lớp cho mọi cạnh không có anchor.
    cnt = Counter(d[key][i] for d in train_data for i in range(1, len(d['sentences'])) if d[key][i] >= 0)
    w = torch.tensor([1.0 / max(cnt[k], 1) ** 0.5 for k in range(R)])
    return w / w.mean()


class SPARK(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.C = C
        self.bert = AutoModel.from_pretrained(C.backbone)
        D = self.bert.config.hidden_size
        self.typed = {'LRL': ('rel_anchor', len(LOGICAL), LOGICAL_FALLBACK),
                      'CAL': ('act_anchor', len(ACTS), ACT_FALLBACK)}
        self.layers = nn.ModuleDict()
        self.typers = nn.ModuleDict()
        v1 = C.arch == 'v1'
        rgcn = (lambda R: RGCNv1(D, R)) if v1 else (lambda R: RGCN(D, R, C.rgcn_layers))
        for s in C.streams:
            if s == 'LKL':
                self.layers[s] = (LKLv1 if v1 else LKL)(D, C.cnn_kernel)
            elif s == 'CRL':
                self.layers[s] = (CRLv1 if v1 else CRL)(D)
            elif s == 'SIL':
                self.layers[s] = rgcn(4)
            else:
                R = self.typed[s][1]
                self.layers[s] = rgcn(R)
                if C.typing == 'learned':
                    self.typers[s] = EdgeTyper(D, R, C.typing_hidden)
                    self.register_buffer(f'aux_w_{s}', anchor_class_weights(self.typed[s][0], R))
        self.fusion = (MultiHopV1 if v1 else MultiHop)(D, len(C.streams), C.multihop_p, C.multihop_lambda)
        self.classifier = nn.Sequential(nn.Dropout(C.dropout), nn.Linear(D * len(C.streams), C.num_classes))

    def encode(self, batch):
        out = self.bert(input_ids=batch['input_ids'], attention_mask=batch['attention_mask']).last_hidden_state
        g, w = out[batch['node_seq']].float(), batch['tok_w'].unsqueeze(-1)
        pooled = (g * w).sum(1) / w.sum(1).clamp(min=1.0)
        B, N = batch['node_mask'].shape
        H = pooled.new_zeros(B, N, pooled.size(-1))
        H[batch['node_b'], batch['node_i']] = pooled
        return H

    def edge_types(self, name, H, batch):
        key, R, fallback = self.typed[name]
        anchor = batch[key]
        if self.C.typing == 'v1rules' and name == 'LRL':
            return F.one_hot(batch['rel_v1'], R).float(), None
        if self.C.typing in ('rules', 'v1rules'):
            idx = torch.where(anchor >= 0, anchor, torch.full_like(anchor, fallback))
            return F.one_hot(idx, R).float(), None
        logits = self.typers[name](H)
        p = logits.softmax(-1)
        T = F.one_hot(p.argmax(-1), R).float() + p - p.detach()
        if self.C.anchor_override:
            T = torch.where((anchor >= 0).unsqueeze(-1), F.one_hot(anchor.clamp(min=0), R).float(), T)
        return T, logits

    def forward(self, batch):
        H = self.encode(batch)
        with torch.autocast(device_type=H.device.type, enabled=False):
            m = batch['node_mask'].unsqueeze(-1).float()
            edge_mask = batch['node_mask'].clone()
            edge_mask[:, 0] = False
            outs, aux, typing = [], H.new_zeros(()), {}
            for s in self.C.streams:
                if s == 'LKL':
                    outs.append(self.layers[s](H, m))
                elif s == 'CRL':
                    outs.append(self.layers[s](H, batch['crl_adj'], m))
                elif s == 'SIL':
                    outs.append(self.layers[s](H, batch['sil_adj'], m))
                else:
                    T, logits = self.edge_types(s, H, batch)
                    outs.append(self.layers[s](H, typed_adjacency(T, edge_mask.float()), m))
                    anchor = batch[self.typed[s][0]]
                    if logits is not None:
                        valid = (anchor >= 0) & edge_mask
                        if valid.any():
                            aux = aux + F.cross_entropy(logits[valid], anchor[valid], weight=getattr(self, f'aux_w_{s}'))
                    typing[s] = (T.argmax(-1), None if logits is None else logits.argmax(-1), anchor, edge_mask)
            if self.C.arch == 'v1':
                # v1: hội thoại chỉ 1 lượt thì các luồng đồ thị trả về chính H.
                single = (batch['node_mask'].sum(1) == 1)[:, None, None]
                outs = [o if s == 'LKL' else torch.where(single, H, o) for s, o in zip(self.C.streams, outs)]
            logits = self.classifier(self.fusion(outs, batch['last']))
        return logits, aux, typing


class FocalLoss(nn.Module):
    def __init__(self, gamma, weight):
        super().__init__()
        self.gamma, self.weight = gamma, weight

    def forward(self, logits, y):
        ce = F.cross_entropy(logits, y, weight=self.weight, reduction='none')
        return (((1 - torch.exp(-ce)) ** self.gamma) * ce).mean()


def make_criterion():
    if C.loss == 'ce':
        return nn.CrossEntropyLoss()
    counts = Counter(d['label'] for d in train_data)
    w = torch.tensor([1.0 / max(counts[c], 1) ** 0.5 for c in range(C.num_classes)])
    return FocalLoss(C.focal_gamma, (w / w.sum()).to(C.device))
''')

code(r'''
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


def to_device(batch):
    return {k: v.to(C.device) if torch.is_tensor(v) else v for k, v in batch.items()}


def make_loader(data, shuffle):
    return DataLoader(data, batch_size=C.batch_size, shuffle=shuffle, collate_fn=collate)


def scores(y, p):
    f1 = f1_score(y, p, labels=[0, 1, 2], average=None, zero_division=0)
    return {**{f'f1_{n}': 100 * f1[i] for i, n in enumerate(C.label_names)},
            'macro_f1': 100 * f1.mean(), 'acc': 100 * accuracy_score(y, p)}


def evaluate(model, loader):
    model.eval()
    ys, ps, tts, ids, edge_rows = [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = to_device(batch)
            with torch.autocast(device_type=C.device.type, dtype=torch.float16, enabled=C.use_amp):
                logits, _, typing = model(batch)
            ys += batch['labels'].tolist(); ps += logits.argmax(-1).tolist()
            tts += batch['target_types']; ids += batch['ids']
            for s, (final, head, anchor, em) in typing.items():
                for b, i in em.nonzero().tolist():
                    edge_rows.append({'stream': s, 'id': batch['ids'][b], 'turn': i, 'final': final[b, i].item(),
                                      'head': None if head is None else head[b, i].item(),
                                      'anchor': anchor[b, i].item()})
    return scores(ys, ps),pd.DataFrame({'id': ids, 'true': ys, 'pred': ps, 'target_type': tts}), pd.DataFrame(edge_rows)


def typing_summary(edges):
    out = {}
    for s, g in edges.groupby('stream'):
        names = LOGICAL if s == 'LRL' else ACTS
        unanch = g[g['anchor'] < 0]
        out[s] = {'edges': len(g), 'anchored_%': round(100 * float((g['anchor'] >= 0).mean()), 1),
                  'final_dist_%': {names[k]: round(100 * float(v), 1) for k, v in g['final'].value_counts(normalize=True).items()},
                  'unanchored_dist_%': {names[k]: round(100 * float(v), 1) for k, v in unanch['final'].value_counts(normalize=True).items()}}
        if g['head'].notna().any():
            a = g[(g['anchor'] >= 0)]
            out[s]['head_vs_anchor_acc_%'] = round(100 * float((a['head'] == a['anchor']).mean()), 1) if len(a) else None
    return out


def run_seed(seed):
    set_seed(seed)
    tag = f'{DATASET}_{PRESET}_{C.encoding}_seed{seed}' + ('_debug' if C.debug else '')
    train_loader, dev_loader, test_loader = make_loader(train_data, True), make_loader(dev_data, False), make_loader(test_data, False)
    model = SPARK(C).to(C.device)
    bert_p = [p for n, p in model.named_parameters() if n.startswith('bert.')]
    head_p = [p for n, p in model.named_parameters() if not n.startswith('bert.')]
    opt = torch.optim.AdamW([{'params': bert_p, 'lr': C.bert_lr}, {'params': head_p, 'lr': C.head_lr}],
                            weight_decay=C.weight_decay)
    steps = math.ceil(len(train_loader) / C.accum_steps) * C.max_epochs
    sched = get_linear_schedule_with_warmup(opt, int(C.warmup_ratio * steps), max(steps, 1))
    scaler = torch.amp.GradScaler(C.device.type, enabled=C.use_amp)
    criterion = make_criterion()

    best, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(1, C.max_epochs + 1):
        model.train()
        opt.zero_grad()
        tot_main = tot_aux = 0.0
        for step, batch in enumerate(tqdm(train_loader, desc=f'seed {seed} epoch {epoch}')):
            batch = to_device(batch)
            with torch.autocast(device_type=C.device.type, dtype=torch.float16, enabled=C.use_amp):
                logits, aux, _ = model(batch)
            main = criterion(logits.float(), batch['labels'])
            loss = main + C.aux_weight * aux
            scaler.scale(loss / C.accum_steps).backward()
            tot_main += main.item(); tot_aux += aux.item()
            if (step + 1) % C.accum_steps == 0 or step + 1 == len(train_loader):
                if C.max_grad_norm:
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), C.max_grad_norm)
                scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
        dev, _, _ = evaluate(model, dev_loader)
        history.append({'epoch': epoch, 'loss': tot_main / len(train_loader), 'aux': tot_aux / len(train_loader),
                        'dev_macro_f1': dev['macro_f1'], 'dev_acc': dev['acc']})
        print(f"  epoch {epoch}: loss={history[-1]['loss']:.4f} aux={history[-1]['aux']:.4f} | "
              f"dev Macro-F1={dev['macro_f1']:.2f} Acc={dev['acc']:.2f}")
        if dev['macro_f1'] > best:
            best, bad = dev['macro_f1'], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= C.patience:
                print(f'  early stop tại epoch {epoch}')
                break

    model.load_state_dict(best_state)
    test, preds, edges = evaluate(model, test_loader)
    result = {'dataset': DATASET, 'preset': PRESET, 'encoding': C.encoding, 'seed': seed, 'debug': C.debug,
              'streams': C.streams, 'typing': C.typing, 'best_dev_macro_f1': best, 'test': test,
              'typing_test': typing_summary(edges) if len(edges) else {}, 'history': history}
    json.dump(result, open(f'{C.out_dir}/results_{tag}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    preds.to_csv(f'{C.out_dir}/preds_{tag}.csv', index=False)
    if len(edges):
        txt = {d['id']: d['sentences'] for d in test_data}
        sample = edges[edges['anchor'] < 0].sample(min(200, int((edges['anchor'] < 0).sum())), random_state=0)
        sample = sample.assign(prev=[txt[i][t - 1] for i, t in zip(sample['id'], sample['turn'])],
                               curr=[txt[i][t] for i, t in zip(sample['id'], sample['turn'])],
                               type=[(LOGICAL if s == 'LRL' else ACTS)[k] for s, k in zip(sample['stream'], sample['final'])],
                               ok='')
        sample[['stream', 'prev', 'curr', 'type', 'ok']].to_csv(f'{C.out_dir}/typing_audit_{tag}.csv',
                                                                index=False, encoding='utf-8-sig')
    del model
    if C.device.type == 'cuda':
        torch.cuda.empty_cache()
    return result
''')

code(r'''
result = run_seed(C.seed)
t = result['test']
table = pd.DataFrame([{**{n: t[f'f1_{n}'] for n in C.label_names}, 'Macro-F1 (All)': t['macro_f1'], 'Accuracy': t['acc']}],
                     index=[f'SPARK ({PRESET})']).round(2)
print(f'\nKẾT QUẢ TEST — {DATASET} | seed {C.seed} (F1 từng nhãn, Macro-F1 tổng, Accuracy)')
display(table)
''')

nb = {'cells': [], 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 5}
for i, (kind, src) in enumerate(cells):
    lines = src.split('\n')
    source = [l + '\n' for l in lines[:-1]] + [lines[-1]]
    c = {'cell_type': kind, 'id': f'c{i:02d}', 'metadata': {}, 'source': source}
    if kind == 'code':
        c.update(execution_count=None, outputs=[])
    nb['cells'].append(c)
json.dump(nb, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('wrote', OUT, len(cells), 'cells')
