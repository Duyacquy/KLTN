# ==============================================================================
# [SCD] ADAPTER STANCEOSAURUS — chỉ đọc dữ liệu về định dạng chung của SCD (không chứa phương pháp).
# Người dùng = raw_usernames (mã toàn cục); thứ tự = đúng thứ tự của train_df/dev_df/test_df (loader không xáo).
# ==============================================================================
SCD_LANG = 'en'
_SCD_DF = {'train': train_df, 'dev': dev_df, 'test': test_df}
_SCD_LOADER = {'dev': dev_loader, 'test': test_loader}
_SCD_RAW = {}


def scd_raw(mode):
    if mode not in _SCD_RAW:
        out = []
        for x in _SCD_DF[mode].to_dict('records'):
            s, us = x['scd_sentences'], x['scd_users']
            out.append(dict(target=x['target'], text=s[-1], user=us[-1], parent_user=us[-2] if len(s) > 1 else None,
                            key=(x['target'], tuple(s)), prefix_key=(x['target'], tuple(s[:-1])),
                            label=int(x['label']), ttype='c'))
        _SCD_RAW[mode] = out
    return _SCD_RAW[mode]


@torch.no_grad()
def scd_probs(mode):
    model.eval()
    out = []
    for batch in _SCD_LOADER[mode]:
        with torch.cuda.amp.autocast(enabled=config.use_amp):
            _, logits = model(input_ids=batch['input_ids'].to(config.device),
                              attention_mask=batch['attention_mask'].to(config.device),
                              dia_idx=batch['dia_idx'], edges=batch['edges'], relations=batch['relations'], labels=None)
        out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def scd_report(y, p, types, title):
    print(f'[{title}] classification report (Supporting = Favor, Refuting = Against, Other = Neutral):')
    print(classification_report(y, p, labels=[0, 1, 2], target_names=label_names, digits=4, zero_division=0))


if os.path.exists(config.best_model_path):
    model.load_state_dict(torch.load(config.best_model_path, map_location=config.device))
print(f"[SCD] Đã nạp checkpoint {globals().get('SCD_BASE', 'LRKF v1')} tốt nhất (chọn trên dev).")
