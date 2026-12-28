# ==============================================================================
# M4 — PHE NÀO ỦNG HỘ CHỦ ĐỀ: phần DỮ LIỆU (dùng chung cho notebook Kaggle và tools/m4_local.py, tools/m4_baseline.py).
# Thiết kế + tiêu chí chốt trước: docs/M4_THIET_KE.txt. Chỉ định nghĩa hàm, không chạy gì khi import.
#   - Nhóm chủ đề: các chủ đề dùng chung hội thoại (cặp gương 'X' / '反对X', 'X不好'...) là 1 nhóm độc lập.
#   - Mỗi nhóm train lấy 1 cách phát biểu bằng random.Random(0) -> chủ đề dạng phủ định vẫn có mặt.
#   - Chia chéo 5 phần theo nhóm, CHỈ trên train. Dev và test không tham gia huấn luyện.
#   - Thước đo (a): % CHỦ ĐỀ mà TB điểm phe ủng hộ thật > TB điểm phe phản đối thật (mỗi phe ≥ 2 bài).
# ==============================================================================
import collections, glob, json, random
import numpy as np

CFG_ALL = {
    # chars = số KÝ TỰ tối đa trước khi tokenize: (chủ đề, cha, con) — như M1 'tgt+par'
    'zscsd': dict(model='hfl/chinese-roberta-wwm-ext', files=('train_data.json', 'dev_data.json', 'test_data.json'),
                  max_len=256, chars=(40, 120, 150), lr=2e-5, epochs=4, seed=1234, lang='zh'),
    'stance': dict(model='vinai/bertweet-base', files=('train_conversations.json', 'dev_conversations.json', 'test_conversations.json'),
                   max_len=128, chars=(160, 200, 280), lr=2e-5, epochs=5, seed=42, lang='en'),
}
N_FOLDS = 5


def find(name):
    for root in ('/kaggle/input', 'D:/KLTN/data', '.'):
        hits = sorted(glob.glob(f'{root}/**/{name}', recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError(name)


def load_split(ds, split):
    """y: 0 ủng hộ, 1 phản đối, 2 trung lập (nhãn gốc). idx = vị trí trong file = chỉ số dùng chung với dump LRKF / M2."""
    f = CFG_ALL[ds]['files'][('train', 'dev', 'test').index(split)]
    out = []
    for i, x in enumerate(json.load(open(find(f), encoding='utf-8'))):
        s = [str(v) for v in x['sentences']]
        out.append(dict(idx=i, target=str(x['target']), child=s[-1], parent=s[-2] if len(s) > 1 else '', depth=len(s) - 1,
                        sents=tuple(s), user=str(x['speakers'][-1]), y=int(x['label'])))
    return out


def topic_groups(ex):
    """{chủ đề: mã nhóm}: gộp các chủ đề có chung ít nhất 1 chuỗi hội thoại giống hệt."""
    by = collections.OrderedDict()
    for e in ex:
        by.setdefault(e['sents'], []).append(e['target'])
    root = {e['target']: e['target'] for e in ex}

    def f(a):
        while root[a] != a:
            a = root[a]
        return a
    for ts in by.values():
        for b in ts[1:]:
            root[f(b)] = f(ts[0])
    return {t: f(t) for t in root}


def pick_phrasing(ex):
    """Mỗi nhóm chủ đề giữ 1 cách phát biểu (ngẫu nhiên, cố định rng 0). Trả về danh sách mẫu còn lại."""
    g, members = topic_groups(ex), collections.OrderedDict()
    for t in dict.fromkeys(e['target'] for e in ex):
        members.setdefault(g[t], []).append(t)
    rng = random.Random(0)
    keep = {sorted(ts)[rng.randrange(len(ts))] for ts in members.values()}
    return [e for e in ex if e['target'] in keep]


def make_folds(ex, k=N_FOLDS):
    ts = sorted({e['target'] for e in ex})
    return {ts[j]: i % k for i, j in enumerate(np.random.default_rng(0).permutation(len(ts)))}


def camps(ex, min_n=2):
    """{chủ đề: (chỉ số bài ủng hộ, chỉ số bài phản đối)}, chỉ giữ chủ đề có ≥ min_n bài mỗi phe."""
    d = collections.OrderedDict()
    for i, e in enumerate(ex):
        if e['y'] < 2:
            d.setdefault(e['target'], ([], []))[e['y']].append(i)
    return {t: (np.array(a), np.array(b)) for t, (a, b) in d.items() if len(a) >= min_n and len(b) >= min_n}


def topic_hits(g, ex):
    """Thước đo (a): {chủ đề: đúng hướng hay không} với phe THẬT."""
    g = np.asarray(g, float)
    return {t: bool(g[a].mean() > g[b].mean()) for t, (a, b) in camps(ex).items()}


def text_a(e, cfg):
    """Đầu vào A = chủ đề + bài cha, y hệt 'tgt+par' của M1. B = bài cuối."""
    ct, cp, _ = cfg['chars']
    if cfg['lang'] == 'zh':
        return f'话题：{e["target"][:ct]}' + (f'｜回复：{e["parent"][:cp]}' if e['parent'] else '｜原帖')
    return f'Topic: {e["target"][:ct]}' + (f' | Replying to: {e["parent"][:cp]}' if e['parent'] else ' | Original post')
