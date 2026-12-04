import json, sys, os, re
nb_path, dataset, preset = sys.argv[1], sys.argv[2], sys.argv[3]
encoding = sys.argv[4] if len(sys.argv) > 4 else None
os.chdir(os.path.dirname(os.path.abspath(__file__)))
nb = json.load(open(nb_path, encoding='utf-8'))
src = []
for c in nb['cells']:
    if c['cell_type'] != 'code':
        continue
    s = ''.join(c['source'])
    s = '\n'.join(l for l in s.split('\n') if not l.startswith('!'))
    s = s.replace("DATASET = 'zscsd'", f"DATASET = '{dataset}'").replace("PRESET = 'full5'", f"PRESET = '{preset}'")
    
    if encoding:
        s = s.replace('ENCODING = None', f"ENCODING = '{encoding}'")
    src.append(s)

import transformers
from transformers import AutoConfig, AutoModel
_orig = AutoModel.from_pretrained


def tiny(name, **kw):
    cfg = AutoConfig.from_pretrained(name)
    cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.intermediate_size = 64, 1, 2, 128
    return AutoModel.from_config(cfg)


AutoModel.from_pretrained = tiny
g = {'display': lambda x: print(x.to_string() if hasattr(x, 'to_string') else x), '__name__': '__main__'}
for i, s in enumerate(src):
    exec(compile(s, f'cell{i}', 'exec'), g)
