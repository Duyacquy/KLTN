import json, sys, os
nb = json.load(open(sys.argv[1], encoding='utf-8'))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoConfig, AutoModel
def tiny(name, **kw):
    cfg = AutoConfig.from_pretrained(name)
    cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.intermediate_size = 64, 1, 2, 128
    return AutoModel.from_config(cfg)
AutoModel.from_pretrained = tiny
g = {'display': print, '__name__': '__main__'}
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code': continue
    s = '\n'.join(l for l in ''.join(c['source']).split('\n') if not l.startswith('!'))
    s = s.replace('"debug": False', '"debug": True')
    exec(compile(s, f'cell{i}', 'exec'), g)
