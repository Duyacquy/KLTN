"""STSP v2 — S4: thêm chế độ 'rule_pred' (HỢP LỆ) vào notebook oracle.
Luật người nói lúc dự đoán, nguồn = dự đoán của mô hình (đã lan truyền đệ quy), độ mạnh S chọn trên DEV."""
import json

R = [
    ("    def is_gold(j):\n        return mode is not None and j < n - 1 and tl[j] >= 0\n",
     "    def is_gold(j):\n        return mode in ('gold', 'rule') and j < n - 1 and tl[j] >= 0\n"),
    ("        if mode == 'rule':\n"
     "            m, d = torch.zeros((), device=H.device), 0\n"
     "            for k in range(i - 1, -1, -1):\n"
     "                g = int(spk[k])\n"
     "                if is_gold(k) and tl[k] != 2 and g in (0, 1):\n"
     "                    d = (1 if tl[k] == 0 else -1) * (1 if g == 0 else -1)\n"
     "                    m = torch.tensor(RULE_STRENGTH * d, device=H.device)\n"
     "                    break\n",
     "        if mode in ('rule', 'rule_pred'):\n"
     "            m, d = torch.zeros((), device=H.device), 0\n"
     "            for k in range(i - 1, -1, -1):\n"
     "                g = int(spk[k])\n"
     "                if g not in (0, 1):\n"
     "                    continue\n"
     "                if mode == 'rule':                       # ORACLE: nguồn = nhãn thật\n"
     "                    if not (is_gold(k) and tl[k] != 2):\n"
     "                        continue\n"
     "                    pol, S = (1.0 if tl[k] == 0 else -1.0), RULE_STRENGTH\n"
     "                else:                                    # [S4] HỢP LỆ: nguồn = dự đoán (đã lan truyền) của mô hình\n"
     "                    qk = qs[k]\n"
     "                    if int(qk.argmax()) == 2:\n"
     "                        continue\n"
     "                    pol, S = float(qk[0] - qk[1]), self.rule_strength\n"
     "                sgn = 1 if g == 0 else -1               # cùng người: giữ chiều | người ở lượt ngay trước: đảo chiều\n"
     "                d = sgn * (1 if pol > 0 else -1)\n"
     "                m = torch.tensor(S * sgn * pol, device=H.device)\n"
     "                break\n"),
    ("    for mode in ['gold', 'rule', None]:", "    for mode in ['gold', 'rule', 'rule_pred', None]:"),
    ("            ('Oracle-rule (nguồn = nhãn thật, luật)', logs['rule']['final'])]",
     "            ('Oracle-rule (nguồn = nhãn thật, luật)', logs['rule']['final']),\n"
     "            ('S4 rule-pred — HỢP LỆ (nguồn = dự đoán)', logs['rule_pred']['final'])]"),
    ("    gain = mf1(logs['gold']['final'], full) - mf1(loc, full)\n",
     "    rp = logs['rule_pred']['final'] if stsp.rule_strength > 0 else base['final']   # S = 0 -> giữ nguyên S3\n"
     "    f1c = f1_score(trues, rp, labels=[0, 1, 2], average=None, zero_division=0) * 100\n"
     "    print('\\n' + '=' * 104)\n"
     "    print(f'KẾT QUẢ S4 (HỢP LỆ, báo cáo được) — luật người nói lúc dự đoán, S = {stsp.rule_strength} chọn trên dev')\n"
     "    print('  ' + ' | '.join(f'{label_names[c]} {f1c[c]:.2f}' for c in range(3))\n"
     "          + f' | Macro-F1 {f1c.mean():.2f} | Accuracy {100 * (rp == trues).mean():.2f}')\n"
     "    print('=' * 104)\n\n"
     "    gain = mf1(logs['gold']['final'], full) - mf1(loc, full)\n"),
]

SELECT = '''

def select_rule_strength(eval_dev, stsp, grid):
    """[S4] Chọn độ mạnh S của luật trên DEV (không đụng test). Trả 0 nếu không S nào hơn S3 trên dev."""
    stsp.oracle = None
    stsp.reset_stats()
    base = eval_dev()
    print(f'[S4] Dev Macro-F1 của S3 (không luật): {base:.2f}')
    best_s, best_f = 0.0, base
    stsp.oracle = 'rule_pred'
    for s in grid:
        stsp.rule_strength = s
        stsp.reset_stats()
        f = eval_dev()
        print(f'     S = {s:<5} -> dev Macro-F1 {f:.2f}')
        if f > best_f:
            best_s, best_f = s, f
    stsp.oracle = None
    print(f'[S4] Chọn S = {best_s} (dev Macro-F1 {best_f:.2f})')
    return best_s

RULE_GRID = [0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
'''

MD = ('# STSP v2 — S4: luật người nói lúc dự đoán (HỢP LỆ) + oracle\n\n'
      '**Train y hệt S3** (cùng checkpoint). Oracle trước đó cho thấy: trên ZS-CSD, nếu biết đúng lập trường các lượt trước thì '
      'luật "cùng người nói → giữ chiều, người ở lượt ngay trước → đảo chiều" đưa Macro-F1 từ 42.32 lên 50.80, trong khi lan truyền '
      'học được chỉ dùng được +0.97 của phần đó.\n\n'
      '**S4 (hợp lệ, báo cáo được):** áp luật đó lúc dự đoán nhưng **nguồn = dự đoán của mô hình**, không dùng nhãn thật. '
      'Lan truyền đệ quy từ đầu hội thoại: dự đoán của lượt trước đã được luật điều chỉnh rồi mới truyền tiếp. '
      'Độ mạnh của luật S được **chọn trên tập dev**; test chỉ chạy một lần với S đã chọn. '
      'Neutral vẫn do ℓ_n quyết định (như S3).\n\n'
      'Cell cuối in: chọn S trên dev → bảng oracle có thêm dòng **S4 rule-pred** → dòng **KẾT QUẢ S4** (F1 từng nhãn, Macro-F1, Accuracy) '
      'để đưa vào bảng báo cáo. Các dòng Oracle chỉ để chẩn đoán.\n\n---\n\n')


def build(src, dst, cell, call_old, call_new, renames):
    nb = json.load(open(src, encoding='utf-8'))
    s = ''.join(nb['cells'][cell]['source'])
    for a, b in R:
        assert s.count(a) == 1, a[:70]
        s = s.replace(a, b)
    s = s.replace("SelectiveStancePropagation.forward = _oracle_forward   # patch cho cả instance đã tạo\n",
                  "SelectiveStancePropagation.forward = _oracle_forward   # patch cho cả instance đã tạo\n" + SELECT, 1)
    assert s.count(call_old) == 1
    s = s.replace(call_old, call_new)
    lines = s.split('\n')
    nb['cells'][cell]['source'] = [l + '\n' for l in lines[:-1]] + [lines[-1]]
    for c in nb['cells']:
        t = ''.join(c['source'])
        for a, b in renames:
            t = t.replace(a, b)
        lines = t.split('\n')
        c['source'] = [l + '\n' for l in lines[:-1]] + [lines[-1]]
    t = MD + ''.join(nb['cells'][0]['source'])
    lines = t.split('\n')
    nb['cells'][0]['source'] = [l + '\n' for l in lines[:-1]] + [lines[-1]]
    json.dump(nb, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('wrote', dst)


build('D:/KLTN/notebooks/02_stsp/stsp2-oracle-zscsd.ipynb', 'D:/KLTN/notebooks/02_stsp/stsp2-s4-zscsd.ipynb', 9,
      "oracle_logs = run_oracle_analysis(",
      "trainer.model.stsp.rule_strength = select_rule_strength(lambda: 100 * trainer.evaluate_iter(mode='dev')[0], trainer.model.stsp, RULE_GRID)\n"
      "oracle_logs = run_oracle_analysis(",
      [('"model_type": "STSP_v2_S3",', '"model_type": "STSP_v2_S4",')])
build('D:/KLTN/notebooks/02_stsp/stsp2-oracle-stance.ipynb', 'D:/KLTN/notebooks/02_stsp/stsp2-s4-stance.ipynb', 10,
      "oracle_logs = run_oracle_analysis(",
      "model.stsp.rule_strength = select_rule_strength(lambda: 100 * evaluate_model(model, dev_loader, label_names)[0], model.stsp, RULE_GRID)\n"
      "oracle_logs = run_oracle_analysis(",
      [("best_stsp2_s3_stanceosaurus.pt", "best_stsp2_s4_stanceosaurus.pt"),
       ("stanceosaurus_stsp2_s3_results.csv", "stanceosaurus_stsp2_s4_results.csv")])
