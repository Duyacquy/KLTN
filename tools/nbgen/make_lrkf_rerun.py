"""Sinh 2 notebook chạy lại LRKF (bản sạch, dùng để quay video thực nghiệm).

  notebooks/06_lrkf_rerun/lrkf-zscsd-seed1234.ipynb        <- code từ notebooks/04_scd/scd-zscsd-seed1234.ipynb (phần LRKF)
  notebooks/06_lrkf_rerun/lrkf-stanceosaurus-seed42.ipynb  <- code từ notebooks/04_scd/scd-stance-unified-seed42.ipynb (phần LRKF)

Giữ nguyên mọi phép tính và thứ tự dùng số ngẫu nhiên của notebook gốc (khởi tạo mô hình, xáo train,
mỗi lần duyệt DataLoader dev/test); chỉ bỏ chú thích, phần SCD, chế độ debug, AMP (đang tắt) và evidence (đang tắt).
Chạy: python tools/nbgen/make_lrkf_rerun.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, 'notebooks', '06_lrkf_rerun')


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n').splitlines(keepends=True)}


def code(text):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': text.strip('\n').splitlines(keepends=True)}


def save(name, cells):
    nb = {'cells': cells,
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python'}},
          'nbformat': 4, 'nbformat_minor': 5}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, name), 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print('->', os.path.join(OUT_DIR, name))


MODEL_COMMON = '''
class LocalKnowledgeLayer(nn.Module):
    def __init__(self, dim, kernel_size=3):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad)
        self.act = nn.GELU()

    def forward(self, H):
        x = H.T.unsqueeze(0)
        x = self.act(self.conv1(x))
        x = self.conv2(x)
        return x.squeeze(0).T


class GCNLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.w0 = nn.Linear(dim, dim)
        self.w1 = nn.Linear(dim, dim)
        self.act = nn.GELU()

    def forward(self, H, adj_norm):
        h = self.act(adj_norm @ self.w0(H))
        h = adj_norm @ self.w1(h)
        return h


class RGCNLayer(nn.Module):
    def __init__(self, dim, num_relations):
        super().__init__()
        self.num_relations = num_relations
        self.w_rel = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_relations)])
        self.w_self = nn.Linear(dim, dim)
        self.act = nn.GELU()

    def forward(self, H, rel_adj_list):
        out = self.w_self(H)
        for r, adj_r in enumerate(rel_adj_list):
            out = out + self.w_rel[r](adj_r @ H)
        return self.act(out)


def build_adjacency(n, edges, device):
    A = torch.eye(n, device=device)
    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0
    deg = A.sum(dim=1)
    deg_inv_sqrt = torch.pow(deg.clamp(min=1e-6), -0.5)
    D_inv_sqrt = torch.diag(deg_inv_sqrt)
    return D_inv_sqrt @ A @ D_inv_sqrt


def build_relational_adjacency(n, edges, relations, num_relations, device):
    mats = [torch.zeros(n, n, device=device) for _ in range(num_relations)]
    for (i, j), r in zip(edges, relations):
        mats[r][i, j] = 1.0
        mats[r][j, i] = 1.0
    normed = []
    for A in mats:
        deg = A.sum(dim=1)
        deg_inv = torch.where(deg > 0, 1.0 / deg, torch.zeros_like(deg))
        normed.append(torch.diag(deg_inv) @ A)
    return normed


class MultiHopAttentionFusion(nn.Module):
    def __init__(self, dim, n_iters=3, lam=0.1):
        super().__init__()
        self.n_iters = n_iters
        self.lam = lam
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.ModuleList([nn.Linear(dim, 1) for _ in range(3)])

    def forward(self, Hl, Hs, Hr, anchor_idx):
        streams = [Hl, Hs, Hr]
        for _ in range(self.n_iters):
            new_streams = []
            for k, Hk in enumerate(streams):
                anchor = Hk[anchor_idx].unsqueeze(0)
                scores = self.proj[k](Hk * anchor).squeeze(-1)
                c = torch.sigmoid(scores).unsqueeze(-1)
                update = self.norm(c * Hk)
                new_streams.append(Hk + self.lam * update)
            streams = new_streams
        return torch.cat([s[anchor_idx] for s in streams], dim=-1)
'''

MODEL_BODY = '''
        dim = self.{bb}.config.hidden_size
        self.lkl = LocalKnowledgeLayer(dim, kernel_size=config.cnn_kernel)
        self.crl = GCNLayer(dim)
        self.lrl = RGCNLayer(dim, num_relations=config.num_relations_logical)
        self.fusion = MultiHopAttentionFusion(dim, n_iters=config.multihop_iters, lam=config.multihop_lambda)
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim * 3, config.num_classes))
        self.criterion = nn.CrossEntropyLoss()
'''

FORWARD_STREAMS = '''
        logits_list = []
        for d_id, (st, ed) in enumerate(dia_idx):
            H = all_H[st:ed]
            n = H.size(0)
            e, r = edges[d_id], relations[d_id]
            Hl = self.lkl(H)
            if n > 1:
                adj = build_adjacency(n, e, H.device)
                Hs = self.crl(H, adj)
                rel_adjs = build_relational_adjacency(n, e, r, self.config.num_relations_logical, H.device)
                Hr = self.lrl(H, rel_adjs)
            else:
                Hs, Hr = H, H
            logits_list.append(self.fusion(Hl, Hs, Hr, anchor_idx=n - 1))

        logits = self.classifier(torch.stack(logits_list))
        loss = self.criterion(logits, labels) if labels is not None else None
        return loss, logits
'''

# ----------------------------------------------------------------------------------------------
# ZS-CSD (seed 1234)
# ----------------------------------------------------------------------------------------------
ZS = [
    md('''
# LRKF trên ZS-CSD (seed 1234)

Kaggle: bật GPU, thêm dataset chứa `train_data.json`, `dev_data.json`, `test_data.json` vào Input, rồi **Run All**.
'''),
    code('''
# Cài đặt thư viện và tìm thư mục dữ liệu
!pip install -q python-box transformers scikit-learn tqdm

import os
import glob

found = glob.glob("/kaggle/input/**/train_data.json", recursive=True) + glob.glob("./**/train_data.json", recursive=True)
if not found:
    raise FileNotFoundError("Không tìm thấy train_data.json trong Input")
DATA_DIR = os.path.dirname(found[0])
print("Dữ liệu:", DATA_DIR)
'''),
    code('''
# Cấu hình huấn luyện
from box import Box
import torch

config = Box({
    "train_path": os.path.join(DATA_DIR, "train_data.json"),
    "dev_path": os.path.join(DATA_DIR, "dev_data.json"),
    "test_path": os.path.join(DATA_DIR, "test_data.json"),
    "bert_dir": "hfl/chinese-roberta-wwm-ext",
    "epoch_size": 30,
    "early_stop_patience": 3,
    "batchsize": 8,
    "accum_steps": 2,
    "bert_lr": 1e-5,
    "gnn_lr": 1e-4,
    "weight_decay": 1e-6,
    "warmup_steps": 0,
    "adam_epsilon": 1e-8,
    "max_grad_norm": 1.0,
    "cnn_kernel": 3,
    "num_relations_logical": 4,
    "multihop_iters": 3,
    "multihop_lambda": 0.1,
    "num_classes": 3,
    "seed": 1234,
})
config.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Thiết bị: {config.device} | seed: {config.seed} | batch: {config.batchsize}x{config.accum_steps} | tối đa {config.epoch_size} epoch, patience {config.early_stop_patience}")
'''),
    code('''
# Cố định seed
import random
import numpy as np
import torch.nn as nn


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


set_seed(config.seed)
'''),
    code('''
# Bộ luật từ nối gán quan hệ logic giữa hai lượt liền kề (tiếng Trung)
CONTRASTIVE_MARKERS = ["但是", "不过", "虽然", "然而", "尽管", "可是", "却"]
CAUSAL_MARKERS = ["因为", "所以", "由于", "因此", "以致", "故而"]
SUCCESSION_MARKERS = ["然后", "接着", "首先", "其次", "最后", "同时", "而且", "并且", "还有"]
RELATION_NAMES = ["contrastive", "causal", "succession", "summary"]
RELATION_TO_ID = {name: i for i, name in enumerate(RELATION_NAMES)}


def classify_discourse_relation(curr_text):
    prefix = (curr_text or "").strip()[:12]
    for m in CONTRASTIVE_MARKERS:
        if m in prefix:
            return RELATION_TO_ID["contrastive"]
    for m in CAUSAL_MARKERS:
        if m in prefix:
            return RELATION_TO_ID["causal"]
    for m in SUCCESSION_MARKERS:
        if m in prefix:
            return RELATION_TO_ID["succession"]
    return RELATION_TO_ID["summary"]
'''),
    code('''
# Nạp dữ liệu, mã hóa từng lượt bằng khuôn điền khuyết và tạo DataLoader
import json
from transformers import AutoTokenizer
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


class DialogueDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


class DataProcessor:
    def __init__(self, config):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.bert_dir)
        self.mask_token_id = self.tokenizer.mask_token_id

    def read_data(self, mode):
        content = json.load(open(self.config[f"{mode}_path"], "r", encoding="utf-8"))
        return [self.parse_dialogue(d) for d in tqdm(content, desc=f"Đọc {mode}")]

    def parse_dialogue(self, dialogue):
        target, speakers, sentences = dialogue["target"], dialogue["speakers"], dialogue["sentences"]
        n = len(sentences)
        input_ids_list, mask_positions = [], []
        for idx, sen in enumerate(sentences):
            prompt = f'[CLS]在话语"{sen}"中，用户{speakers[idx]}对[SEP]{target}[SEP]的立场为[MASK][SEP]'
            ids = self.tokenizer.convert_tokens_to_ids(self.tokenizer.tokenize(prompt))
            mpos = ids.index(self.mask_token_id) if self.mask_token_id in ids else max(len(ids) - 2, 0)
            input_ids_list.append(ids)
            mask_positions.append(mpos)
        return {
            "input_ids": input_ids_list,
            "mask_positions": mask_positions,
            "edges": [(i - 1, i) for i in range(1, n)],
            "relations": [classify_discourse_relation(sentences[i]) for i in range(1, n)],
            "label": dialogue["label"],
            "target_type": dialogue.get("target_type", "n"),
        }

    def collate_fn(self, batch):
        all_ids, mask_indices, dia_idx = [], [], []
        edges_list, relations_list, labels, target_types = [], [], [], []
        curr = 0
        for item in batch:
            n = len(item["input_ids"])
            dia_idx.append((curr, curr + n))
            curr += n
            all_ids.extend(item["input_ids"])
            mask_indices.extend(item["mask_positions"])
            edges_list.append(item["edges"])
            relations_list.append(item["relations"])
            labels.append(item["label"])
            target_types.append(item["target_type"])
        max_len = max(len(ids) for ids in all_ids)
        device = self.config.device
        return {
            "input_ids": torch.tensor([ids + [0] * (max_len - len(ids)) for ids in all_ids], dtype=torch.long).to(device),
            "input_masks": torch.tensor([[1] * len(ids) + [0] * (max_len - len(ids)) for ids in all_ids], dtype=torch.long).to(device),
            "mask_indices": torch.tensor(mask_indices, dtype=torch.long).to(device),
            "dia_idx": dia_idx,
            "edges": edges_list,
            "relations": relations_list,
            "label": torch.tensor(labels, dtype=torch.long).to(device),
            "target_type": target_types,
        }

    def get_loaders(self):
        loaders = []
        for mode in ["train", "dev", "test"]:
            dataset = DialogueDataset(self.read_data(mode))
            loaders.append(DataLoader(dataset, batch_size=self.config.batchsize, shuffle=(mode == "train"), collate_fn=self.collate_fn))
        return loaders


train_loader, dev_loader, test_loader = DataProcessor(config).get_loaders()
print(f"Train: {len(train_loader.dataset)} | Dev: {len(dev_loader.dataset)} | Test: {len(test_loader.dataset)}")
'''),
    code('''
# Kiến trúc LRKF: ba luồng LKL (CNN), CRL (GCN), LRL (R-GCN) và hợp nhất chú ý đa bước
from transformers import AutoModel
''' + MODEL_COMMON + '''

class LRKF(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.bert = AutoModel.from_pretrained(config.bert_dir)
''' + MODEL_BODY.format(bb='bert') + '''
    def forward(self, input_ids, input_masks, mask_indices, dia_idx, edges, relations, labels=None):
        out = self.bert(input_ids=input_ids, attention_mask=input_masks).last_hidden_state
        all_H = out[torch.arange(out.size(0), device=out.device), mask_indices, :]
''' + FORWARD_STREAMS + '''

model = LRKF(config).to(config.device)
print(f"Số tham số: {sum(p.numel() for p in model.parameters()):,}")
'''),
    code('''
# Bộ tối ưu AdamW (lr riêng cho mô hình nền và các tầng mới) và lịch learning rate
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

backbone_params = list(model.bert.parameters())
other_params = [p for n, p in model.named_parameters() if not n.startswith("bert.")]
optimizer = AdamW([
    {"params": backbone_params, "lr": float(config.bert_lr), "weight_decay": float(config.weight_decay)},
    {"params": other_params, "lr": float(config.gnn_lr), "weight_decay": float(config.weight_decay)},
], eps=float(config.adam_epsilon))
total_steps = (len(train_loader) // config.accum_steps) * config.epoch_size
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=config.warmup_steps, num_training_steps=max(total_steps, 1))
'''),
    code('''
# Hàm huấn luyện một epoch, hàm đánh giá và bảng kết quả
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score


def run_model(data):
    return model(data["input_ids"], data["input_masks"], data["mask_indices"], data["dia_idx"],
                 data["edges"], data["relations"], data["label"])


def train_one_epoch():
    model.train()
    running_loss = 0.0
    optimizer.zero_grad()
    n_batches = len(train_loader)
    for step, data in enumerate(tqdm(train_loader, desc="Train")):
        loss, _ = run_model(data)
        loss = loss / config.accum_steps
        loss.backward()
        running_loss += loss.item() * config.accum_steps
        if (step + 1) % config.accum_steps == 0 or (step + 1) == n_batches:
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
    return running_loss / n_batches


def evaluate(loader, desc):
    model.eval()
    total_loss, trues, preds, types = 0.0, [], [], []
    with torch.no_grad():
        for data in tqdm(loader, desc=desc):
            loss, logits = run_model(data)
            total_loss += loss.item()
            preds.extend(np.argmax(logits.detach().cpu().numpy(), -1))
            trues.extend(data["label"].detach().cpu().numpy().reshape(-1))
            types.extend(data["target_type"])
    return total_loss / len(loader), np.array(trues), np.array(preds), np.array([str(t).lower().strip() for t in types])


def result_table(trues, preds, types):
    rows = []
    for name, mask in [("Tất cả", np.ones(len(trues), dtype=bool)), ("Cụm danh từ", types == "n"), ("Mệnh đề", types == "c")]:
        f1 = f1_score(trues[mask], preds[mask], average=None, labels=[0, 1, 2], zero_division=0) * 100
        macro = f1_score(trues[mask], preds[mask], average="macro", zero_division=0) * 100
        rows.append({"Target": name, "Số mẫu": int(mask.sum()), "F1 Ủng hộ": f1[0], "F1 Phản đối": f1[1],
                     "F1 Trung lập": f1[2], "Macro-F1": macro, "Accuracy": accuracy_score(trues[mask], preds[mask]) * 100})
    return pd.DataFrame(rows).round(2)
'''),
    code('''
# Huấn luyện, dừng sớm theo Macro-F1 trên dev; đánh giá test mỗi khi có checkpoint tốt hơn
best_dev_f1, patience_counter, best = -1.0, 0, None
for epoch in range(1, config.epoch_size + 1):
    train_loss = train_one_epoch()
    dev_loss, dev_trues, dev_preds, _ = evaluate(dev_loader, "Dev")
    dev_f1 = f1_score(dev_trues, dev_preds, average="macro", zero_division=0)
    print(f"Epoch {epoch} | Train loss {train_loss:.4f} | Dev loss {dev_loss:.4f} | Dev Macro-F1 {dev_f1 * 100:.2f}")

    if dev_f1 > best_dev_f1:
        best_dev_f1, patience_counter = dev_f1, 0
        _, test_trues, test_preds, test_types = evaluate(test_loader, "Test")
        best = {"epoch": epoch, "trues": test_trues, "preds": test_preds, "types": test_types}
        torch.save(model.state_dict(), "best_lrkf_zscsd.pt")
        print(f"  -> Checkpoint tốt nhất mới (Dev Macro-F1 {dev_f1 * 100:.2f})")
    else:
        patience_counter += 1
        print(f"  -> Không cải thiện {patience_counter}/{config.early_stop_patience}")
        if patience_counter >= config.early_stop_patience:
            print(f"Dừng sớm tại epoch {epoch}")
            break
'''),
    code('''
# Kết quả trên tập test của checkpoint tốt nhất
print(f"Checkpoint tốt nhất: epoch {best['epoch']} (Dev Macro-F1 {best_dev_f1 * 100:.2f})")
display(result_table(best["trues"], best["preds"], best["types"]))
'''),
]

# ----------------------------------------------------------------------------------------------
# Stanceosaurus (seed 42)
# ----------------------------------------------------------------------------------------------
EN = [
    md('''
# LRKF trên Stanceosaurus dạng hội thoại (seed 42)

Kaggle: bật GPU và Internet, thêm dataset `Stanceosaurus_reconstructed_dialogues` (chứa `train_conversations.json`, `dev_conversations.json`, `test_conversations.json`) vào Input, rồi **Run All**.
'''),
    code('''
# Cài đặt thư viện và tìm thư mục dữ liệu
!pip install -q transformers openpyxl emoji python-box scikit-learn

import os
import glob
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score
from tqdm.auto import tqdm
from box import Box

found = glob.glob("/kaggle/input/**/train_conversations.json", recursive=True) + glob.glob("./**/train_conversations.json", recursive=True)
if not found:
    raise FileNotFoundError("Không tìm thấy train_conversations.json trong Input")
JSON_DIR = os.path.dirname(found[0])
print("Dữ liệu:", JSON_DIR)
'''),
    code('''
# Cấu hình huấn luyện và cố định seed
config = Box({
    "json_dir": JSON_DIR,
    "model_name": "vinai/bertweet-base",
    "num_classes": 3,
    "max_seq_len": 128,
    "batch_size": 8,
    "accum_steps": 2,
    "learning_rate": 1e-5,
    "gnn_lr": 1e-4,
    "weight_decay": 1e-6,
    "adam_epsilon": 1e-8,
    "warmup_ratio": 0.0,
    "max_grad_norm": 1.0,
    "num_epochs": 30,
    "early_stop_patience": 3,
    "cnn_kernel": 3,
    "num_relations_logical": 4,
    "multihop_iters": 3,
    "multihop_lambda": 0.1,
    "seed": 42,
    "best_model_path": "./best_lrkf_stanceosaurus.pt",
})


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


set_seed(config.seed)
config.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Thiết bị: {config.device} | seed: {config.seed} | batch: {config.batch_size}x{config.accum_steps} | tối đa {config.num_epochs} epoch, patience {config.early_stop_patience}")
'''),
    code('''
# Bộ luật từ nối gán quan hệ logic giữa hai lượt liền kề (tiếng Anh) và nạp dữ liệu hội thoại
CONTRASTIVE_MARKERS = {"but", "however", "although", "though", "yet", "nevertheless", "on the other hand", "despite"}
CAUSAL_MARKERS = {"because", "since", "as a result", "due to", "therefore", "so that", "thus"}
SUCCESSION_MARKERS = {"then", "next", "after that", "first", "second", "finally", "meanwhile", "also", "and"}
RELATION_NAMES = ["contrastive", "causal", "succession", "summary"]
RELATION_TO_ID = {name: i for i, name in enumerate(RELATION_NAMES)}


def classify_discourse_relation(curr_text):
    t = curr_text.strip().lower()
    first_words = " ".join(t.split()[:4])
    for m in CONTRASTIVE_MARKERS:
        if t.startswith(m) or f" {m} " in first_words:
            return RELATION_TO_ID["contrastive"]
    for m in CAUSAL_MARKERS:
        if t.startswith(m) or f" {m} " in first_words:
            return RELATION_TO_ID["causal"]
    for m in SUCCESSION_MARKERS:
        if t.startswith(m):
            return RELATION_TO_ID["succession"]
    return RELATION_TO_ID["summary"]


def load_dialogues(filename):
    with open(os.path.join(config.json_dir, filename), "r", encoding="utf-8") as f:
        samples = json.load(f)
    dialogues = []
    for s in samples:
        sentences, speakers = list(s["sentences"]), list(s["speakers"])
        n = len(sentences)
        dialogues.append({
            "target": str(s["target"]).strip(),
            "sentences": sentences,
            "speakers": speakers,
            "edges": [(i - 1, i) for i in range(1, n)],
            "relations": [classify_discourse_relation(sentences[i]) for i in range(1, n)],
            "label": int(s["label"]),
        })
    return dialogues


train_data = load_dialogues("train_conversations.json")
dev_data = load_dialogues("dev_conversations.json")
test_data = load_dialogues("test_conversations.json")
label_names = ["Supporting", "Refuting", "Other"]
print(f"Train: {len(train_data)} | Dev: {len(dev_data)} | Test: {len(test_data)}")
'''),
    code('''
# Mã hóa từng lượt bằng khuôn điền khuyết (cắt phần câu nếu vượt 128 token) và tạo DataLoader
tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=False)
MASK_ID, PAD_ID = tokenizer.mask_token_id, tokenizer.pad_token_id
PREFIX, SUFFIX = tokenizer.tokenize('In the utterance "'), tokenizer.tokenize("is")


def prompt_ids(sen, spk, target):
    middle = tokenizer.tokenize(f'" , the stance of user {spk} towards')
    target_toks = tokenizer.tokenize(str(target))[:48]
    sen_toks = tokenizer.tokenize(str(sen))
    fixed = 1 + len(PREFIX) + len(middle) + 1 + len(target_toks) + 1 + len(SUFFIX) + 2
    if len(sen_toks) > config.max_seq_len - fixed:
        sen_toks = sen_toks[:max(0, config.max_seq_len - fixed)]
    toks = ([tokenizer.bos_token] + PREFIX + sen_toks + middle + [tokenizer.sep_token] + target_toks
            + [tokenizer.sep_token] + SUFFIX + [tokenizer.mask_token, tokenizer.eos_token])
    return tokenizer.convert_tokens_to_ids(toks)


class DialogueDataset(Dataset):
    def __init__(self, dialogues):
        self.data = []
        for item in dialogues:
            ids = [prompt_ids(s, item["speakers"][j], item["target"]) for j, s in enumerate(item["sentences"])]
            self.data.append({"ids": ids, "mask_pos": [x.index(MASK_ID) for x in ids], "edges": item["edges"],
                              "relations": item["relations"], "label": item["label"]})

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def collate_fn(batch):
    all_ids, mask_idx, dia_idx = [], [], []
    edges_list, relations_list, labels_list = [], [], []
    curr = 0
    for sample in batch:
        n = len(sample["ids"])
        dia_idx.append((curr, curr + n))
        curr += n
        all_ids.extend(sample["ids"])
        mask_idx.extend(sample["mask_pos"])
        edges_list.append(sample["edges"])
        relations_list.append(sample["relations"])
        labels_list.append(sample["label"])
    L = max(len(x) for x in all_ids)
    return {
        "input_ids": torch.tensor([x + [PAD_ID] * (L - len(x)) for x in all_ids], dtype=torch.long),
        "attention_mask": torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in all_ids], dtype=torch.long),
        "mask_indices": torch.tensor(mask_idx, dtype=torch.long),
        "dia_idx": dia_idx,
        "edges": edges_list,
        "relations": relations_list,
        "labels": torch.tensor(labels_list, dtype=torch.long),
    }


train_loader = DataLoader(DialogueDataset(train_data), batch_size=config.batch_size, shuffle=True, collate_fn=collate_fn)
dev_loader = DataLoader(DialogueDataset(dev_data), batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn)
test_loader = DataLoader(DialogueDataset(test_data), batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn)
print("DataLoader sẵn sàng")
'''),
    code('''
# Kiến trúc LRKF: ba luồng LKL (CNN), CRL (GCN), LRL (R-GCN) và hợp nhất chú ý đa bước
''' + MODEL_COMMON + '''

class LRKF(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.backbone = AutoModel.from_pretrained(config.model_name)
''' + MODEL_BODY.format(bb='backbone') + '''
    def forward(self, input_ids, attention_mask, mask_indices, dia_idx, edges, relations, labels=None):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        all_H = out[torch.arange(out.size(0), device=out.device), mask_indices]
''' + FORWARD_STREAMS + '''

model = LRKF(config).to(config.device)
print(f"Số tham số: {sum(p.numel() for p in model.parameters()):,}")
'''),
    code('''
# Bộ tối ưu AdamW (lr riêng cho mô hình nền và các tầng mới) và lịch learning rate
backbone_params = list(model.backbone.parameters())
other_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
optimizer = AdamW([
    {"params": backbone_params, "lr": config.learning_rate},
    {"params": other_params, "lr": config.gnn_lr},
], weight_decay=config.weight_decay, eps=config.adam_epsilon)
total_steps = (len(train_loader) // config.accum_steps) * config.num_epochs
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * config.warmup_ratio), num_training_steps=max(total_steps, 1))
'''),
    code('''
# Hàm chạy mô hình trên một batch và hàm đánh giá
def run_model(batch, with_labels):
    labels = batch["labels"].to(config.device) if with_labels else None
    return model(input_ids=batch["input_ids"].to(config.device), attention_mask=batch["attention_mask"].to(config.device),
                 mask_indices=batch["mask_indices"].to(config.device), dia_idx=batch["dia_idx"],
                 edges=batch["edges"], relations=batch["relations"], labels=labels)


def evaluate(loader):
    model.eval()
    trues, preds = [], []
    with torch.no_grad():
        for batch in loader:
            _, logits = run_model(batch, with_labels=False)
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            trues.extend(batch["labels"].numpy())
    return np.array(trues), np.array(preds)
'''),
    code('''
# Huấn luyện, dừng sớm theo Macro-F1 trên dev và lưu checkpoint tốt nhất
best_dev_f1, patience_counter = 0.0, 0
for epoch in range(1, config.num_epochs + 1):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    loop = tqdm(train_loader, desc=f"Epoch {epoch}/{config.num_epochs}")
    for step, batch in enumerate(loop):
        loss, _ = run_model(batch, with_labels=True)
        loss = loss / config.accum_steps
        loss.backward()
        total_loss += loss.item() * config.accum_steps
        if (step + 1) % config.accum_steps == 0 or (step + 1) == len(train_loader):
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()
        loop.set_postfix({"loss": f"{total_loss / (step + 1):.3f}"})

    dev_trues, dev_preds = evaluate(dev_loader)
    dev_f1 = f1_score(dev_trues, dev_preds, labels=[0, 1, 2], average="macro", zero_division=0)
    print(f"Epoch {epoch} | Train loss {total_loss / len(train_loader):.4f} | Dev Macro-F1 {dev_f1 * 100:.2f} | Dev Acc {accuracy_score(dev_trues, dev_preds) * 100:.2f}")

    if dev_f1 > best_dev_f1:
        best_dev_f1, patience_counter, best_epoch = dev_f1, 0, epoch
        torch.save(model.state_dict(), config.best_model_path)
        print(f"  -> Checkpoint tốt nhất mới (Dev Macro-F1 {dev_f1 * 100:.2f})")
    else:
        patience_counter += 1
        print(f"  -> Không cải thiện {patience_counter}/{config.early_stop_patience}")
        if patience_counter >= config.early_stop_patience:
            print(f"Dừng sớm tại epoch {epoch}")
            break
'''),
    code('''
# Kết quả trên tập test của checkpoint tốt nhất
model.load_state_dict(torch.load(config.best_model_path, map_location=config.device))
test_trues, test_preds = evaluate(test_loader)
f1 = f1_score(test_trues, test_preds, labels=[0, 1, 2], average=None, zero_division=0) * 100
print(f"Checkpoint tốt nhất: epoch {best_epoch} (Dev Macro-F1 {best_dev_f1 * 100:.2f})")
display(pd.DataFrame([{
    "F1 Ủng hộ": f1[0], "F1 Phản đối": f1[1], "F1 Trung lập": f1[2],
    "Macro-F1": f1_score(test_trues, test_preds, labels=[0, 1, 2], average="macro", zero_division=0) * 100,
    "Accuracy": accuracy_score(test_trues, test_preds) * 100,
}]).round(2))
'''),
]

if __name__ == '__main__':
    save('lrkf-zscsd-seed1234.ipynb', ZS)
    save('lrkf-stanceosaurus-seed42.ipynb', EN)
