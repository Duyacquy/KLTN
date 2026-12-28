# --- Hugging Face: vinai/bertweet-base là GATED repo (lỗi 401 nếu không đăng nhập) ---
# Cần: (1) vào https://huggingface.co/vinai/bertweet-base bấm đồng ý điều khoản để được cấp quyền;
#      (2) tạo token "Read" ở https://huggingface.co/settings/tokens ;
#      (3) Kaggle: Add-ons -> Secrets -> thêm secret tên HF_TOKEN, BẬT cho notebook này (mỗi notebook phải bật riêng).
# Token chỉ đọc từ Kaggle Secrets / biến môi trường, KHÔNG ghi vào notebook.
import os
try:
    from kaggle_secrets import UserSecretsClient
    _hf_tok = UserSecretsClient().get_secret('HF_TOKEN')
except Exception:
    _hf_tok = os.environ.get('HF_TOKEN')
if _hf_tok:
    os.environ['HF_TOKEN'] = _hf_tok.strip()
_has_tok = bool(_hf_tok); del _hf_tok

# Thử tải 1 file nhỏ ngay từ đầu, để hỏng thì hỏng ở đây kèm lý do rõ ràng.
import huggingface_hub
try:
    huggingface_hub.hf_hub_download('vinai/bertweet-base', 'config.json')
    print(f'--> [HF] Truy cập được vinai/bertweet-base ({"dùng secret HF_TOKEN" if _has_tok else "không cần token"}).')
except Exception as e:
    _why = ('Đã có HF_TOKEN nhưng vẫn không vào được: kiểm tra tài khoản của token đã bấm đồng ý ở trang mô hình (bước 1) chưa, và token là loại "Read" '
            '(token fine-grained phải bật quyền đọc gated repo).' if _has_tok else
            'Notebook này CHƯA thấy secret HF_TOKEN: Add-ons -> Secrets -> bật HF_TOKEN cho notebook (bước 3), rồi chạy lại cell này.')
    raise RuntimeError(f'Không tải được vinai/bertweet-base. {_why}\nLỗi gốc: {type(e).__name__}: {str(e).strip().splitlines()[0] if str(e).strip() else ""}') from None
