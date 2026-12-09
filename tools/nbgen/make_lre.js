// Bước P2 cải tiến giai đoạn 1: LRKF-LE = LRKF v1 + CẠNH XA trong đồ thị quan hệ (LRL).
//   LRKF v1: mọi luồng chỉ thấy ≤2 lượt trước (CNN k3×2, GCN 2 lớp, RGCN 1 lớp trên chuỗi i-1 -> i);
//            ~50% mẫu ZS / ~46% mẫu Stance có lượt nằm ngoài tầm (kể cả bài gốc).
//   LE     : LRL (RGCN 1 lớp) giữ nguyên 4 kiểu cạnh discourse trên chuỗi, THÊM 2 kiểu cạnh xa:
//            4 = same_speaker (lượt i <-> lượt j < i-1 của CÙNG người nói), 5 = root_link (lượt i >= 2 <-> bài gốc)
//            -> bài cuối nhận trực tiếp (1 bước) thông tin từ bài gốc và mọi bài trước của chính người viết.
//   CRL (GCN) vẫn chỉ dùng chuỗi: build_adjacency(n, e[:n-1]) (n-1 cạnh đầu của e luôn là chuỗi i-1 -> i).
// Mọi thứ khác giữ nguyên LRKF v1. Cuối notebook: adapter + cell SCD dùng chung (giai đoạn 2).
// Sinh: lrkf-le-zscsd.ipynb, lrkf-le-stance.ipynb.   Chạy: node tools/nbgen/make_lre.js (từ gốc repo)
const fs = require('fs');
const path = require('path');
const { NB } = require('./paths');   // vị trí notebook trong notebooks/<nhóm>/
const ROOT = path.resolve(__dirname, '..', '..');
const H = f => fs.readFileSync(path.join(__dirname, f), 'utf8').replace(/\r\n/g, '\n');

const toSrc = t => { const L = t.split('\n'); return L.map((l, i) => i < L.length - 1 ? l + '\n' : l); };
const src = c => Array.isArray(c.source) ? c.source.join('') : c.source;
const load = f => JSON.parse(fs.readFileSync(NB(f), 'utf8'));
const save = (f, nb) => { fs.writeFileSync(NB(f), JSON.stringify(nb, null, 1) + '\n'); console.log('wrote', f); };
const newId = () => Math.random().toString(16).slice(2, 10);
const codeCell = t => ({ cell_type: 'code', execution_count: null, id: newId(), metadata: {}, outputs: [], source: toSrc(t.replace(/\n+$/, '')) });

function replaceOnce(nb, a, b) {
  let hits = 0;
  for (const c of nb.cells) {
    const s = src(c);
    const n = s.split(a).length - 1;
    if (n) { hits += n; c.source = toSrc(s.split(a).join(b)); }
  }
  if (hits !== 1) throw new Error(`"${a.slice(0, 70)}" khớp ${hits} lần (cần đúng 1)`);
}

const BASE_NAME = "SCD_BASE = 'LRKF-LE'   # tên mô hình nền (giai đoạn 1) in trong bảng SCD\n";

// Đoạn Python thêm cạnh xa, chèn ngay sau dòng tính `relations` (biến speakers đã có sẵn ở cả 2 notebook)
const LONG_EDGES =
  "        # [LE] cạnh xa cho LRL: 4 = same_speaker (j < i-1, cùng người nói), 5 = root_link (i >= 2 <-> bài gốc)\n" +
  "        for i in range(2, n):\n" +
  "            edges.append((0, i)); relations.append(5)\n" +
  "            for j in range(i - 1):\n" +
  "                if speakers[j] == speakers[i]:\n" +
  "                    edges.append((j, i)); relations.append(4)\n";

const STATS = v =>
  "from collections import Counter\n" +
  `_c = Counter(r for x in ${v} for r in x)\n` +
  "print('[LE] kiểu cạnh LRL: ' + ', '.join(f'{nm}={_c[k]}' for k, nm in enumerate(\n" +
  "      ['contrastive', 'causal', 'succession', 'summary', 'same_speaker (xa)', 'root_link (xa)'])))\n";

const MD = ds =>
  `# LRKF-LE + SCD (${ds}) — bước P2 cải tiến giai đoạn 1: cạnh xa\n\n` +
  '**Chỉ đổi MỘT thành phần so với LRKF v1:** đồ thị của luồng quan hệ (LRL) được thêm **2 kiểu cạnh xa**; ' +
  '4 kiểu cạnh discourse trên chuỗi i−1 → i giữ nguyên, RGCN vẫn 1 lớp (chỉ đổi số kiểu quan hệ 4 → 6). CRL (GCN) vẫn chỉ dùng chuỗi.\n' +
  '- `same_speaker`: lượt i ↔ mọi lượt j < i−1 của **cùng người nói**;\n' +
  '- `root_link`: lượt i (i ≥ 2) ↔ **bài gốc**.\n\n' +
  '**Cơ sở:** (1) LRKF v1 chỉ nhìn ≤ 2 lượt trước: ~50% mẫu ZS-CSD / ~46% mẫu Stanceosaurus có lượt nằm ngoài tầm, kể cả bài gốc; ' +
  '(2) thống kê TRAIN: một người giữ cùng chiều ~94% ở cả 2 dataset; trên ZS-CSD, bài gốc quyết định chiều của cả cây; ' +
  '(3) thí nghiệm B (luồng cạnh người nói CÓ cạnh xa) +1.0 trên Stanceosaurus, còn P1 (chỉ đổi kiểu cạnh liền kề, không cạnh xa) không giúp; ' +
  '(4) tiền lệ: RGCN với quan hệ phụ thuộc người nói trong hội thoại — DialogueGCN (Ghosal et al., EMNLP 2019), DAG-ERC (Shen et al., ACL 2021).\n\n' +
  '**Giai đoạn 2:** cell SCD dùng chung (giống hệt các notebook `scd-*`, `lrkf-srl-*`) trên checkpoint LRKF-LE tốt nhất.\n\n' +
  '**Mốc:** LRKF v1 ZS-CSD 45.61 / Stanceosaurus 61.80 (TB 53.71); + SCD 46.19 / 63.24 (TB 54.72). ' +
  'Nhiễu 1 lần chạy ~±2–4 F1 (ZS chọn checkpoint ở epoch 1) → nếu tăng thì chạy lại lần 2 trước khi giữ.\n\n' +
  '**Kết quả cần gửi:** dòng `[LE] kiểu cạnh LRL`, epoch của best model, bảng kết quả test, toàn bộ output cell SCD.\n\n---\n\n';

// ---- ZS-CSD ----
{
  const nb = load('relational-knowledge-fusion-with-zscsd.ipynb');
  replaceOnce(nb, '"model_type": "Relational_Knowledge_Fusion",', '"model_type": "LRKF_LE_SCD",');
  replaceOnce(nb, '"num_relations_logical": 4,   # contrastive, causal, succession, summary',
    '"num_relations_logical": 6,   # contrastive, causal, succession, summary + [LE] same_speaker, root_link');
  replaceOnce(nb,
    '        relations = [classify_discourse_relation(sentences_raw[i - 1], sentences_raw[i]) for i in range(1, n)]\n',
    '        relations = [classify_discourse_relation(sentences_raw[i - 1], sentences_raw[i]) for i in range(1, n)]\n' + LONG_EDGES);
  replaceOnce(nb, '                adj = build_adjacency(n, e, out.device)\n',
    '                adj = build_adjacency(n, e[:n - 1], out.device)   # [LE] CRL chỉ dùng chuỗi i-1 -> i\n');
  replaceOnce(nb,
    "            res.append(self.parse_dialogue(line))\n        return res\n",
    "            res.append(self.parse_dialogue(line))\n" +
    STATS("(x['relations'] for x in res)").replace(/^(?=.)/gm, '        ') +
    "        print(f'    ({mode})')\n" +
    "        return res\n");
  nb.cells.push(codeCell(BASE_NAME + H('scd_adapter_zscsd.py')));
  nb.cells.push(codeCell(H('scd_cell.py')));
  nb.cells[0].source = toSrc(MD('ZS-CSD') + src(nb.cells[0]));
  save('lrkf-le-zscsd.ipynb', nb);
}

// ---- Stanceosaurus ----
{
  const nb = load('relational-knowledge-fusion-with-stanceosaurus.ipynb');
  replaceOnce(nb, "'num_relations_logical': 4,     # contrastive, causal, succession, summary",
    "'num_relations_logical': 6,     # contrastive, causal, succession, summary + [LE] same_speaker, root_link");
  replaceOnce(nb,
    "        relations = [classify_discourse_relation(sentences[i-1], sentences[i]) for i in range(1, n)]\n",
    "        relations = [classify_discourse_relation(sentences[i-1], sentences[i]) for i in range(1, n)]\n" + LONG_EDGES);
  replaceOnce(nb, "                adj = build_adjacency(n, e, device)\n",
    "                adj = build_adjacency(n, e[:n - 1], device)   # [LE] CRL chỉ dùng chuỗi i-1 -> i\n");
  replaceOnce(nb, "            'label': int(s['label'])\n        })",
    "            'label': int(s['label']),\n" +
    "            'scd_sentences': list(s['sentences']),   # [SCD] câu gốc (không chèn title) + mã người dùng toàn cục\n" +
    "            'scd_users': list(s['raw_usernames'])\n        })");
  replaceOnce(nb, "label_names = ['Supporting', 'Refuting', 'Other']\nprint(f'--> Train=",
    STATS("train_df['relations']") + "print('    (train)')\n" +
    "label_names = ['Supporting', 'Refuting', 'Other']\nprint(f'--> Train=");
  replaceOnce(nb, "'./best_relational_fusion_stanceosaurus.pt'", "'./best_lrkf_le_stanceosaurus.pt'");
  replaceOnce(nb, "'stanceosaurus_p2_relational_fusion_results.csv'", "'stanceosaurus_lrkf_le_results.csv'");
  replaceOnce(nb, "model_name = 'Relational Knowledge Fusion'", "model_name = 'LRKF-LE'");
  nb.cells.push(codeCell(BASE_NAME + H('scd_adapter_stance.py')));
  nb.cells.push(codeCell(H('scd_cell.py')));
  nb.cells[0].source = toSrc(MD('Stanceosaurus') + src(nb.cells[0]));
  save('lrkf-le-stance.ipynb', nb);
}
