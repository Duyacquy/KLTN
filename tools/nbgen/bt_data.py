# ==============================================================================
# BẬC THANG: phần DỮ LIỆU (dùng chung cho notebook Kaggle và tools/bt_local.py). Thiết kế: docs/BAC_THANG_THIET_KE.txt.
# NÚT = (chủ đề, chuỗi câu, chuỗi người nói). Nhãn quan hệ của nút: 1 = khác phe với bài cha, 0 = cùng phe, None = không có nhãn.
# Chỉ định nghĩa hàm, không chạy gì khi import.
# ==============================================================================
if 'load_split' not in globals():                          # chạy ngoài notebook
    from m4_data import *


def add_names(ex, split, ds):
    """Tên người nói thật của từng lượt. Stance: 'speakers' chỉ đánh số trong từng nhánh -> phải dùng raw_usernames."""
    raw = json.load(open(find(CFG_ALL[ds]['files'][('train', 'dev', 'test').index(split)]), encoding='utf-8'))
    out = []
    for e in ex:
        names = tuple(map(str, raw[e['idx']].get('raw_usernames') or raw[e['idx']]['speakers']))
        assert len(names) == len(e['sents'])
        out.append(dict(e, names=names))
    return out


def build_nodes(ex, name):
    """Gộp bài trùng nút. Nút trùng mà nhãn khác nhau: lấy nhãn đa số, hoà -> không dùng để học (vẫn được dự đoán)."""
    g = collections.OrderedDict()
    for e in ex:
        g.setdefault((e['target'], e['sents'], e['names']), []).append(e)
    nodes, n_conf = {}, 0
    for key, es in g.items():
        y = None
        if es[0]['y'] is not None:
            c = collections.Counter(e['y'] for e in es).most_common()
            tie = len(c) > 1 and c[0][1] == c[1][1]; n_conf += len(c) > 1
            y = None if tie else c[0][0]
        nodes[key] = dict(target=key[0], sents=key[1], names=key[2], y=y, idx=[e['idx'] for e in es], pair=None)
    for (t, s, u), nd in nodes.items():                    # nhãn quan hệ: hai người khác nhau, cả hai có lập trường
        if len(s) > 1 and u[-1] != u[-2]:
            p = nodes.get((t, s[:-1], u[:-1]))
            if p is not None and p['y'] in (0, 1) and nd['y'] in (0, 1):
                nd['pair'] = int(p['y'] != nd['y'])
    prs = [n['pair'] for n in nodes.values() if n['pair'] is not None]
    print(f'[BT] {name:5s}: {len({e["target"] for e in ex})} chủ đề, {len(ex)} bài, {len(nodes)} nút' +
          ('' if nodes and es[0]['y'] is None else f' ({n_conf} nút xung đột nhãn) | cặp có nhãn quan hệ {len(prs)}' + (f', khác phe {100 * np.mean(prs):.0f}%' if prs else '')))
    return nodes


def leaf_chains(nodes):
    """Chuỗi LÁ: không là tiền tố của chuỗi khác. own[j] = nút của lượt j nếu chuỗi này 'giữ' nút đó (mỗi nút đúng 1 chuỗi), ngược lại None."""
    pre = {(t, s[:j], u[:j]) for t, s, u in nodes for j in range(1, len(s))}
    out, seen = [], set()
    for (t, s, u) in nodes:
        if (t, s, u) in pre:
            continue
        own = []
        for j in range(1, len(s) + 1):
            k = (t, s[:j], u[:j])
            own.append(k if k in nodes and k not in seen else None); seen.add(k)
        out.append(dict(target=t, sents=s, names=u, own=own))
    got = [k for c in out for k in c['own'] if k]
    assert len(got) == len(set(got)) == len(nodes), 'mỗi nút phải thuộc đúng 1 chuỗi'
    return out
