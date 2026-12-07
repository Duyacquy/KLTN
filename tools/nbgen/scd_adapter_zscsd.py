# ==============================================================================
# [SCD] ADAPTER ZS-CSD — chỉ đọc dữ liệu về định dạng chung của SCD (không chứa phương pháp).
# ==============================================================================
SCD_LANG = 'zh'
_SCD_RAW = {}


def scd_raw(mode):
    if mode not in _SCD_RAW:
        content = json.load(open(getattr(config, f'{mode}_path'), 'r', encoding='utf-8'))
        if config.debug:
            content = content[:30]
        out = []
        for x in content:
            s, spk = x['sentences'], x['speakers']
            out.append(dict(target=x['target'], text=s[-1], user=spk[-1], parent_user=spk[-2] if len(s) > 1 else None,
                            key=(x['target'], tuple(s)), prefix_key=(x['target'], tuple(s[:-1])),
                            label=int(x['label']), ttype=x.get('target_type', 'n'), id=x['id']))
        _SCD_RAW[mode] = out
    return _SCD_RAW[mode]


@torch.no_grad()
def scd_probs(mode):
    loader = {'dev': trainer.devLoader, 'test': trainer.testLoader}[mode]
    assert [it['id'] for it in loader.dataset.data] == [x['id'] for x in scd_raw(mode)], f'{mode}: thứ tự không khớp'
    trainer.model.eval()
    out = []
    for data in loader:
        _, logits = trainer.model(**data)
        out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def scd_report(y, p, types, title):
    trainer.print_paper_comparison_table(y, p, types, epoch_info=title)


trainer.model.load_state_dict(torch.load(os.path.join(trainer.save_dir, 'best_model.pth'), map_location=config.device))
print(f"[SCD] Đã nạp checkpoint {globals().get('SCD_BASE', 'LRKF v1')} tốt nhất (chọn trên dev).")
