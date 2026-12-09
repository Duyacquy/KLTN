"""STSP v2 — S1: thêm prior theo quan hệ người nói cho α và π (sửa sụp π về 'ngược phía' ở ZS-CSD)."""
import json

OLD_INIT = "        self.role = nn.Linear(hidden, 3)\n"
NEW_INIT = ("        self.role = nn.Linear(hidden, 3)\n"
            "        # [S1] Prior theo quan hệ người nói (hàng: cùng người / người ở lượt ngay trước / người khác), học tiếp được.\n"
            "        # Thống kê train: cùng người giữ lập trường 94-99%; trả lời người ở lượt ngay trước đảo cực 58-91%; người khác ~ ngẫu nhiên.\n"
            "        self.role_prior = nn.Parameter(torch.tensor([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]))\n"
            "        self.score_prior = nn.Parameter(torch.tensor([1.0, 1.0, 0.0]))   # giữ 2 nhóm có tín hiệu mạnh trong support từ đầu\n")
OLD_FWD = ("            alpha = sparsemax(torch.cat([self.null_score, self.score(hk).squeeze(-1)]))\n"
           "            pi = self.role(hk).softmax(-1)                                         # (i, 3)\n")
NEW_FWD = ("            alpha = sparsemax(torch.cat([self.null_score, self.score(hk).squeeze(-1) + self.score_prior[spk]]))   # [S1]\n"
           "            pi = (self.role(hk) + self.role_prior[spk]).softmax(-1)                                         # [S1] (i, 3)\n")

MD = ('# STSP v2 — S1: prior quan hệ người nói\n\n'
      '**Chỉ khác `stsp2` ở một điểm.** Ở bản stsp2 trên ZS-CSD, bộ dự đoán quan hệ bị sụp: 100% cặp lượt bị gán "ngược phía", '
      'kể cả cùng một người nói, trong khi dữ liệu train cho thấy cùng người nói giữ lập trường 98.7% (trên các cặp Favor/Against). '
      'Mô hình vì thế loại bỏ hẳn các lượt của cùng người nói (trọng số 0.004), bỏ phí tín hiệu mạnh nhất. '
      'Nguyên nhân: sparsemax cho trọng số đúng bằng 0 nên các lượt đã bị loại không còn gradient để quay lại.\n\n'
      'S1 thêm **prior học được theo quan hệ người nói**, khởi tạo theo thống kê train:\n'
      '- quan hệ: cùng người → cùng phía; người ở lượt ngay trước → ngược phía; người khác → độc lập;\n'
      '- điểm liên quan: +1 cho 2 nhóm đầu để chúng nằm trong tập được chọn ngay từ đầu.\n\n'
      'Mô hình vẫn tự điều chỉnh từng cặp lượt dựa trên nội dung; prior chỉ là điểm xuất phát.\n\n---\n\n')


def patch(src, dst, renames):
    nb = json.load(open(src, encoding='utf-8'))
    hit = 0
    for c in nb['cells']:
        s = ''.join(c['source'])
        if OLD_INIT in s:
            assert s.count(OLD_INIT) == 1 and s.count(OLD_FWD) == 1
            s = s.replace(OLD_INIT, NEW_INIT).replace(OLD_FWD, NEW_FWD)
            hit += 1
        for a, b in renames:
            s = s.replace(a, b)
        lines = s.split('\n')
        c['source'] = [l + '\n' for l in lines[:-1]] + [lines[-1]]
    assert hit == 1
    s0 = MD + ''.join(nb['cells'][0]['source'])
    lines = s0.split('\n')
    nb['cells'][0]['source'] = [l + '\n' for l in lines[:-1]] + [lines[-1]]
    json.dump(nb, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('wrote', dst)


patch('D:/KLTN/notebooks/02_stsp/stsp2-zscsd.ipynb', 'D:/KLTN/notebooks/02_stsp/stsp2-s1-zscsd.ipynb',
      [('"model_type": "STSP_v2",', '"model_type": "STSP_v2_S1",')])
patch('D:/KLTN/notebooks/02_stsp/stsp2-stance.ipynb', 'D:/KLTN/notebooks/02_stsp/stsp2-s1-stance.ipynb',
      [("best_stsp2_stanceosaurus.pt", "best_stsp2_s1_stanceosaurus.pt"),
       ("model_name = 'STSP v2 (RKF-C + Selective-Typed Stance Propagation)'", "model_name = 'STSP v2 S1 (prior quan hệ người nói)'"),
       ("stanceosaurus_stsp2_results.csv", "stanceosaurus_stsp2_s1_results.csv")])
