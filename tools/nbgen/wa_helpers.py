import contextlib
import random as _random

MAX_RUN_EPOCHS = 10   # [WA] chạy cố định chừng này epoch (không dừng sớm) để có đường cong; lịch LR vẫn theo epoch_size như bản gốc


@contextlib.contextmanager
def keep_rng():
    """Lưu rồi khôi phục mọi trạng thái ngẫu nhiên: các lần đánh giá THÊM (tạo DataLoader mới sẽ tiêu thụ RNG)
    không làm đổi thứ tự xáo dữ liệu train -> quỹ đạo train giống hệt bản gốc."""
    st = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
          np.random.get_state(), _random.getstate())
    try:
        yield
    finally:
        torch.set_rng_state(st[0])
        if st[1] is not None:
            torch.cuda.set_rng_state_all(st[1])
        np.random.set_state(st[2])
        _random.setstate(st[3])

