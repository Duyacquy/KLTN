"""STSP v2 — S3 (trên S1): lan truyền CHỈ quyết định Favor vs Against; xác suất Neutral/Other giữ nguyên từ ℓ_i.
Thêm log độ chính xác của lượt trung gian (nguồn lan truyền) — chỉ để phân tích."""
import json

REPS = [
    ("        eye = torch.eye(num_classes)\n        flip = eye.clone()\n        flip[[0, 1]] = flip[[1, 0]]\n"
     "        self.T = nn.Parameter(torch.stack([eye, flip, torch.zeros_like(eye)]) * init_scale)\n",
     "        self.pol_scale = nn.Parameter(torch.tensor(float(init_scale)))   # [S3] độ mạnh của lan truyền cực, học được\n"),
    ("        self.log = {'local': [], 'final': []}\n",
     "        self.log = {'local': [], 'final': []}\n        self.st.update({'mid_n': 0, 'mid_ok': 0, 'mid_loc_ok': 0})\n"),
    ("    def forward(self, local, H, speakers):\n        local, H = local.float(), H.float()\n        n = local.size(0)\n"
     "        zs, qs = [local[0]], [local[0].softmax(-1)]\n",
     "    @staticmethod\n"
     "    def polar_merge(l, m):\n"
     "        \"\"\"[S3] Giữ nguyên P(Neutral) của ℓ; phần xác suất có lập trường chia lại giữa Favor/Against theo ℓ + (m, −m).\"\"\"\n"
     "        p_neu = l.softmax(-1)[2:3]\n"
     "        pol = torch.stack([l[0] + m, l[1] - m]).softmax(-1) * (1 - p_neu)\n"
     "        return torch.cat([pol, p_neu]).clamp(min=1e-8).log()\n\n"
     "    def forward(self, local, H, speakers, turn_labels=None):\n        local, H = local.float(), H.float()\n        n = local.size(0)\n"
     "        z0 = local[0].log_softmax(-1)\n        zs, qs = [z0], [z0.exp()]\n"),
    ("            Tm = torch.einsum('kr,rab->kab', pi, self.T)                           # (i, C, C)\n"
     "            msg = torch.einsum('k,kab,kb->a', alpha[1:], Tm, Q)\n"
     "            z = local[i] + msg\n",
     "            # [S3] cực của lượt nguồn (+ Favor, − Against) × dấu quan hệ (cùng phía +, ngược phía −, độc lập ≈ 0)\n"
     "            m = self.pol_scale * (alpha[1:] * (pi[:, 0] - pi[:, 1]) * (Q[:, 0] - Q[:, 1])).sum()\n"
     "            z = self.polar_merge(local[i], m)\n"),
    ("        if not self.training:\n            self.log['local'].append(int(local[-1].argmax()))\n",
     "        if not self.training and turn_labels is not None:   # [S3] chỉ để phân tích, không dùng cho dự đoán\n"
     "            for j in range(n - 1):\n"
     "                if turn_labels[j] >= 0:\n"
     "                    self.st['mid_n'] += 1\n"
     "                    self.st['mid_ok'] += int(int(zs[j].argmax()) == turn_labels[j])\n"
     "                    self.st['mid_loc_ok'] += int(int(local[j].argmax()) == turn_labels[j])\n"
     "        if not self.training:\n            self.log['local'].append(int(local[-1].argmax()))\n"),
    ("        T = self.T.detach().cpu().numpy()\n"
     "        for r, name in enumerate(['cùng phía', 'ngược phía', 'độc lập']):\n"
     "            print(f'    T[{name}] (hàng = gợi ý cho lượt hiện tại, cột = lập trường lượt nguồn, thứ tự {label_names}):')\n"
     "            for row in T[r]:\n"
     "                print('        ' + '  '.join(f'{v:+.2f}' for v in row))\n",
     "        print(f'    Độ mạnh lan truyền cực (pol_scale) sau khi học: {self.pol_scale.item():+.3f}')\n"
     "        if st['mid_n']:\n"
     "            print(f\"    Accuracy trên {st['mid_n']} lượt trung gian có nhãn (nguồn lan truyền): \"\n"
     "                  f\"cục bộ {100 * st['mid_loc_ok'] / st['mid_n']:.1f}% | sau lan truyền {100 * st['mid_ok'] / st['mid_n']:.1f}%\")\n"),
]
CALLS = [("z = self.stsp(local, H, extra['speakers'][d_id])", "z = self.stsp(local, H, extra['speakers'][d_id], extra['turn_labels'][d_id])"),
         ("z = self.stsp(local, H, kwargs['speakers'][d_id])", "z = self.stsp(local, H, kwargs['speakers'][d_id], kwargs['turn_labels'][d_id])")]

MD = ('# STSP v2 — S3: lan truyền chỉ quyết định Favor/Against\n\n'
      '**Chỉ khác S1 ở một điểm.** Ở S1, quan hệ giữa các lượt đã học đúng (trên Stanceosaurus: cùng người → cùng phía 0.94, '
      'người ở lượt ngay trước → ngược phía 0.80), nhưng lan truyền vẫn làm sai nhiều hơn sửa đúng. Lý do: lan truyền đang tác động '
      'lên cả 3 nhãn, nên kéo các lượt Neutral/Other về phía có lập trường. Trong khi đó, thống kê train cho thấy quan hệ người nói chỉ '
      'dự đoán tốt **chiều** lập trường (giữ hay đảo Favor/Against), không cho biết lượt đó có lập trường hay không '
      '(24–37% lượt sau một lượt có lập trường vẫn là Neutral).\n\n'
      'S3 tách 2 việc:\n'
      '- **Có lập trường hay Neutral:** giữ nguyên xác suất Neutral mà mô hình đoán từ chính câu đó (ℓ_i).\n'
      '- **Favor hay Against:** phần xác suất còn lại mới được lan truyền điều chỉnh: '
      'm = s · Σ_k α_k · (cùng phía − ngược phía)_k · (P_Favor − P_Against)_k, với s là độ mạnh học được.\n\n'
      'Ba ma trận 3×3 của S1 được thay bằng một hệ số s, vì ở mọi lần chạy trước chúng gần như không rời giá trị khởi tạo.\n\n'
      'Sau test có thêm dòng accuracy của các lượt trung gian (nguồn lan truyền), để biết nguồn có đáng tin hơn lượt cuối không.\n\n---\n\n')


def build(src, dst, renames):
    nb = json.load(open(src, encoding='utf-8'))
    done = set()
    for c in nb['cells']:
        s = ''.join(c['source'])
        for k, (a, b) in enumerate(REPS):
            if a in s:
                assert s.count(a) == 1
                s = s.replace(a, b); done.add(('r', k))
        for k, (a, b) in enumerate(CALLS):
            if a in s:
                s = s.replace(a, b); done.add(('c', k))
        for a, b in renames:
            s = s.replace(a, b)
        lines = s.split('\n')
        c['source'] = [l + '\n' for l in lines[:-1]] + [lines[-1]]
    assert sum(1 for d in done if d[0] == 'r') == len(REPS) and any(d[0] == 'c' for d in done), done
    s0 = MD + ''.join(nb['cells'][0]['source'])
    lines = s0.split('\n')
    nb['cells'][0]['source'] = [l + '\n' for l in lines[:-1]] + [lines[-1]]
    json.dump(nb, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('wrote', dst)


build('D:/KLTN/notebooks/02_stsp/stsp2-s1-zscsd.ipynb', 'D:/KLTN/notebooks/02_stsp/stsp2-s3-zscsd.ipynb', [('"model_type": "STSP_v2_S1",', '"model_type": "STSP_v2_S3",')])
build('D:/KLTN/notebooks/02_stsp/stsp2-s1-stance.ipynb', 'D:/KLTN/notebooks/02_stsp/stsp2-s3-stance.ipynb',
      [("best_stsp2_s1_stanceosaurus.pt", "best_stsp2_s3_stanceosaurus.pt"),
       ("model_name = 'STSP v2 S1 (prior quan hệ người nói)'", "model_name = 'STSP v2 S3 (lan truyền chỉ Favor/Against)'"),
       ("stanceosaurus_stsp2_s1_results.csv", "stanceosaurus_stsp2_s3_results.csv")])
