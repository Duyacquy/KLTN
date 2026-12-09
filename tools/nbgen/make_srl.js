// Bước P1 cải tiến giai đoạn 1: LRKF-SRL = LRKF v1, thay nguồn tri thức của LRL.
//   LRL cũ : RGCN trên quan hệ discourse gán bằng LUẬT từ nối (chỉ ~2-9% cạnh có nhãn thật, còn lại 'summary')
//   SRL mới: CÙNG RGCN 1 lớp, CÙNG cạnh (i-1 -> i), nhưng kiểu cạnh suy ra từ ID NGƯỜI NÓI (phủ 100% cạnh):
//            0 = reply_other (trả lời người khác), 1 = reply_self (nối tiếp chính mình)
// Mọi thứ khác (mã hoá, LKL, CRL, multi-hop, loss, seed, config train) giữ nguyên notebook LRKF v1.
// Cuối notebook gắn adapter + cell SCD dùng chung (giai đoạn 2) -> một lần chạy cho cả số giai đoạn 1 và sau SCD.
// Sinh: lrkf-srl-zscsd.ipynb, lrkf-srl-stance.ipynb
// Chạy: node tools/nbgen/make_srl.js   (từ thư mục gốc repo)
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

const BASE_NAME = "SCD_BASE = 'LRKF-SRL'   # tên mô hình nền (giai đoạn 1) in trong bảng SCD\n";

const MD = ds =>
  `# LRKF-SRL + SCD (${ds}) — bước P1 cải tiến giai đoạn 1\n\n` +
  '**Chỉ đổi MỘT thành phần so với LRKF v1:** nguồn kiểu cạnh của luồng quan hệ (LRL).\n\n' +
  '| | LRKF v1 (LRL) | LRKF-SRL (SRL) |\n|---|---|---|\n' +
  '| Kiểu cạnh i−1 → i | contrastive / causal / succession / summary, gán bằng **luật từ nối** | **reply_other** (trả lời người khác) / **reply_self** (nối tiếp chính mình), suy ra từ **ID người nói** |\n' +
  '| Độ phủ | chỉ ~2–9% cạnh có nhãn thật (còn lại rơi về `summary`) → RGCN gần như một GCN thứ hai | 100% cạnh, không cần luật, không ngôn ngữ nào riêng |\n' +
  '| Lớp | RGCN 1 lớp | **cùng** RGCN 1 lớp (chỉ đổi số kiểu quan hệ 4 → 2) |\n\n' +
  '**Cơ sở:** (1) thống kê TRAIN: một người giữ cùng chiều ~94% ở cả 2 dataset; trả lời người khác đảo chiều ~80% (ZS-CSD) / ~52% (Stanceosaurus) ' +
  '→ quan hệ người nói mang tín hiệu lập trường, còn luật từ nối gần như không phủ cạnh nào; ' +
  '(2) thí nghiệm B trước đây (thêm luồng cạnh người nói) +1.0 trên Stanceosaurus; ' +
  '(3) tiền lệ RGCN với kiểu quan hệ phụ thuộc người nói trong hội thoại: DialogueGCN (Ghosal et al., EMNLP 2019), DAG-ERC (Shen et al., ACL 2021). ' +
  'Stanceosaurus trước đây **không đưa thông tin người nói vào mô hình**; ZS-CSD có ID người nói trong prompt nhưng không có trên cạnh.\n\n' +
  '**Giai đoạn 2:** cell SCD dùng chung (giống hệt notebook `scd-*`) chạy trên checkpoint LRKF-SRL tốt nhất, chọn tham số trên dev.\n\n' +
  '**Mốc so sánh (lần chạy LRKF v1 gần nhất):** ZS-CSD 45.61 → +SCD 46.19; Stanceosaurus 61.80 → +SCD 63.24; TB 53.71 → 54.72. ' +
  'Nhiễu giữa các lần train ~±2 F1 → giữ SRL nếu TB 2 dataset tăng ≥ 1 và không dataset nào tụt > 1.5.\n\n' +
  '**Kết quả cần gửi:** dòng thống kê `[SRL]` (số cạnh mỗi kiểu), bảng kết quả test của checkpoint tốt nhất, và toàn bộ output cell SCD cuối notebook.\n\n---\n\n';

// ---- ZS-CSD ----
{
  const nb = load('relational-knowledge-fusion-with-zscsd.ipynb');
  replaceOnce(nb, '"model_type": "Relational_Knowledge_Fusion",', '"model_type": "LRKF_SRL_SCD",');
  replaceOnce(nb, '"num_relations_logical": 4,   # contrastive, causal, succession, summary',
    '"num_relations_logical": 2,   # [SRL] 0 = reply_other (trả lời người khác), 1 = reply_self (nối tiếp chính mình)');
  replaceOnce(nb,
    '        relations = [classify_discourse_relation(sentences_raw[i - 1], sentences_raw[i]) for i in range(1, n)]\n',
    '        # [SRL] kiểu cạnh từ ID người nói thay cho luật từ nối: 0 = reply_other, 1 = reply_self\n' +
    '        relations = [int(speakers[i] == speakers[i - 1]) for i in range(1, n)]\n');
  replaceOnce(nb,
    "            res.append(self.parse_dialogue(line))\n        return res\n",
    "            res.append(self.parse_dialogue(line))\n" +
    "        from collections import Counter\n" +
    "        _c = Counter(r for x in res for r in x['relations'])\n" +
    "        print(f'[SRL] {mode}: cạnh reply_other = {_c[0]}, reply_self = {_c[1]}')\n" +
    "        return res\n");
  nb.cells.push(codeCell(BASE_NAME + H('scd_adapter_zscsd.py')));
  nb.cells.push(codeCell(H('scd_cell.py')));
  nb.cells[0].source = toSrc(MD('ZS-CSD') + src(nb.cells[0]));
  save('lrkf-srl-zscsd.ipynb', nb);
}

// ---- Stanceosaurus ----
{
  const nb = load('relational-knowledge-fusion-with-stanceosaurus.ipynb');
  replaceOnce(nb, "'num_relations_logical': 4,     # contrastive, causal, succession, summary",
    "'num_relations_logical': 2,     # [SRL] 0 = reply_other (trả lời người khác), 1 = reply_self (nối tiếp chính mình)");
  replaceOnce(nb,
    "        relations = [classify_discourse_relation(sentences[i-1], sentences[i]) for i in range(1, n)]\n",
    "        # [SRL] kiểu cạnh từ ID người nói thay cho luật từ nối: 0 = reply_other, 1 = reply_self\n" +
    "        relations = [int(speakers[i] == speakers[i - 1]) for i in range(1, n)]\n");
  replaceOnce(nb, "            'label': int(s['label'])\n        })",
    "            'label': int(s['label']),\n" +
    "            'scd_sentences': list(s['sentences']),   # [SCD] câu gốc (không chèn title) + mã người dùng toàn cục\n" +
    "            'scd_users': list(s['raw_usernames'])\n        })");
  replaceOnce(nb, "label_names = ['Supporting', 'Refuting', 'Other']\nprint(f'--> Train=",
    "from collections import Counter\n" +
    "for _nm, _df in (('train', train_df), ('dev', dev_df), ('test', test_df)):\n" +
    "    _c = Counter(r for x in _df['relations'] for r in x)\n" +
    "    print(f'[SRL] {_nm}: cạnh reply_other = {_c[0]}, reply_self = {_c[1]}')\n" +
    "label_names = ['Supporting', 'Refuting', 'Other']\nprint(f'--> Train=");
  replaceOnce(nb, "'./best_relational_fusion_stanceosaurus.pt'", "'./best_lrkf_srl_stanceosaurus.pt'");
  replaceOnce(nb, "'stanceosaurus_p2_relational_fusion_results.csv'", "'stanceosaurus_lrkf_srl_results.csv'");
  replaceOnce(nb, "model_name = 'Relational Knowledge Fusion'", "model_name = 'LRKF-SRL'");
  nb.cells.push(codeCell(BASE_NAME + H('scd_adapter_stance.py')));
  nb.cells.push(codeCell(H('scd_cell.py')));
  nb.cells[0].source = toSrc(MD('Stanceosaurus') + src(nb.cells[0]));
  save('lrkf-srl-stance.ipynb', nb);
}
