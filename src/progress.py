"""In tiến độ (%) khi chạy đánh giá dài, không thay đổi kết quả mô hình.

Ví dụ dòng in ra:
  2026-12-15 22:50:01 | [hybrid | test_vsec | on] 35% | bước 4: 61% | toàn kế hoạch: 72% | 3m12s

Với ViT5/Hybrid, % lấy từ vòng lặp batch bên trong TransformerCorrector.correct_batch (móc
pretrained_model.PROGRESS_HOOK), nên thứ tự gom batch và đầu ra giữ nguyên như khi không in tiến độ.
ML và BiLSTM chạy nhanh nên chỉ in lúc bắt đầu và kết thúc mỗi tập.

Biến môi trường:
  PROGRESS_STEP=4                         số bước trong kế hoạch 8 bước (để tính % toàn kế hoạch)
  PROGRESS_LOG=outputs/run_logs/<...>.log  ghi thêm từng dòng vào tệp
"""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from datetime import datetime

WEIGHTS = {1: 5, 2: 45, 3: 5, 4: 25, 5: 14, 6: 3, 7: 1, 8: 2}  # tổng 100
_T0 = time.time()
_STEP = {"total": 0, "done": 0}


def start_step(total_units: int) -> None:
    """Khai báo tổng số câu (cộng qua mọi mô hình/tập/lượt) của bước hiện tại."""
    _STEP.update(total=max(1, total_units), done=0)


def emit(msg: str) -> None:
    el = int(time.time() - _T0)
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg} | {el // 60}m{el % 60:02d}s"
    print(line, flush=True)
    path = os.environ.get("PROGRESS_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def _line(label: str, frac: float, n: int) -> str:
    s = f"[{label}] {round(frac * n)}/{n} câu ({frac:.0%})"
    if _STEP["total"]:
        sf = min(1.0, (_STEP["done"] + frac * n) / _STEP["total"])
        step = int(os.environ.get("PROGRESS_STEP", "0") or 0)
        s += f" | bước {step or '?'}: {sf:.0%}"
        if step in WEIGHTS:
            s += f" | toàn kế hoạch: {sum(w for k, w in WEIGHTS.items() if k < step) + WEIGHTS[step] * sf:.0f}%"
    return s


@contextmanager
def track(label: str, n: int, every: float = 0.05):
    """Bao quanh một lượt xử lý n câu; in % sau mỗi ~5% batch ViT5 và khi kết thúc."""
    import pretrained_model

    last = [-1.0]

    def hook(done, total):
        frac = done / max(1, total)
        if frac - last[0] >= every or done >= total:
            last[0] = frac
            emit(_line(label, frac, n))

    emit(_line(label, 0.0, n))
    old, pretrained_model.PROGRESS_HOOK = pretrained_model.PROGRESS_HOOK, hook
    try:
        yield
    finally:
        pretrained_model.PROGRESS_HOOK = old
    if last[0] < 1.0:
        emit(_line(label, 1.0, n))
    _STEP["done"] += n
