import json, sys, os
nb_path = sys.argv[1]
os.chdir(os.path.dirname(os.path.abspath(__file__)))
nb = json.load(open(nb_path, encoding='utf-8'))
from transformers import AutoConfig, AutoModel


def tiny(name, **kw):
    cfg = AutoConfig.from_pretrained(name)
    cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.intermediate_size = 64, 1, 2, 128
    return AutoModel.from_config(cfg)


AutoModel.from_pretrained = tiny
g = {'display': lambda x: print(x.to_string() if hasattr(x, 'to_string') else x), '__name__': '__main__'}
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code':
        continue
    s = ''.join(c['source'])
    s = '\n'.join(l for l in s.split('\n') if not l.startswith('!'))
    s = s.replace('DEBUG_MODE = False', 'DEBUG_MODE = True').replace("'debug_samples_per_class': 40", "'debug_samples_per_class': 12")
    s = s.replace("'hidden_dim': 768", "'hidden_dim': 64")
    exec(compile(s, f'cell{i}', 'exec'), g)
