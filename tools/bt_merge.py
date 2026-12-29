# -*- coding: utf-8 -*-
"""GHÉP LẦN CHẠY LẠI N0 PHẦN 2 (Stance) vào kết quả bậc thang, rồi chấm lại. Quy tắc: docs/KET_QUA_BAC_THANG.txt mục 3. Không đọc nội dung phần test.
  python -X utf8 tools/bt_merge.py      tìm bt_stance_rieng.zip ở D:/KLTN hoặc results/ -> results/bt_dump_sua/ (results/bt_dump/ giữ nguyên)
Sau đó: python -X utf8 tools/bt_local.py --dump=results/bt_dump_sua"""
import glob, json, os, shutil, sys, zipfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace('\\', '/')
A = {a.split('=')[0]: a.split('=', 1)[1] for a in sys.argv[1:]}; SRC, OUT = f'{R}/results/bt_dump', A.get('--ra', f'{R}/results/bt_dump_sua')
new = [A['--moi']] if '--moi' in A else sorted(set(glob.glob(f'{R}/bt_stance_rieng*.zip') + glob.glob(f'{R}/results/**/bt_stance_rieng*.zip', recursive=True)))
assert len(new) == 1, f'cần đúng 1 file bt_stance_rieng.zip, thấy: {new}'
N, T = 'bt_stance_N0_2.json', 'bt_test_stance_N0_2.json'; sap = lambda d: d['log'][-1]['loss'] > .9 * d['log'][0]['loss']
with zipfile.ZipFile(f'{SRC}/bt_stance_A.zip') as zo, zipfile.ZipFile(new[0]) as zn:
    old, d = json.loads(zo.read(N)), json.loads(zn.read(N))
    same = lambda q: [d[q], sorted(d['q']['3L']['held']['idx']), sorted(d['q']['3L']['dev']['idx'])] == [old[q], sorted(old['q']['3L']['held']['idx']), sorted(old['q']['3L']['dev']['idx'])]
    assert sap(old), 'bản cũ không sập -> không có gì để thay'; assert not d['smoke'], 'file chạy thử'; assert all(same(q) for q in ('dataset', 'run', 'fold', 'patience', 'max_epochs')), 'bản mới khác cấu hình hoặc khác tập bài'
    first = json.loads(zn.read('sap_1.json')) if 'sap_1.json' in zn.namelist() else None
    assert d['seed'] == (244 if first else 144) and (first is None or (first['seed'] == 144 and sap(first))), f"seed {d['seed']} không đúng quy tắc"
    print(f"cũ:  seed {old['seed']}, loss {[e['loss'] for e in old['log']]}" + (f"\nlần 1: seed 144, vẫn sập, loss {[e['loss'] for e in first['log']]}" if first else '') + f"\nmới: seed {d['seed']}, loss {[e['loss'] for e in d['log']]}")
    if sap(d):
        sys.exit('CẢ HAI SEED MỚI ĐỀU SẬP -> theo quy tắc: dừng hẳn, không ghép.')
    os.makedirs(OUT, exist_ok=True)
    with zipfile.ZipFile(f'{OUT}/bt_stance_A.zip', 'w', zipfile.ZIP_DEFLATED) as zw:
        for n in zo.namelist():
            zw.writestr(n, (zn if n in (N, T) else zo).read(n))
for f in ('bt_stance_B.zip', 'bt_zscsd_A.zip', 'bt_zscsd_B.zip'):
    shutil.copy2(f'{SRC}/{f}', f'{OUT}/{f}')
print(f'đã ghép vào {OUT}; 59 lần còn lại giữ nguyên. Chấm: python -X utf8 tools/bt_local.py --dump=results/bt_dump_sua')
