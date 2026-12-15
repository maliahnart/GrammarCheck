"""Theo dõi log của một lệnh dài và ghi tiến độ (%) vào outputs/run_logs/.

Đếm các dòng kết quả mà script in ra (ví dụ "[test_vsec] hybrid preserve ...") so với tổng dự kiến,
ghi dòng có thời gian, bước, mô hình/tập hiện tại, % của bước và % toàn kế hoạch.

  python scripts/progress_log.py --src run.log --log outputs/run_logs/X.log --step 2 --name evaluate_all \
      --pattern '^\\[(\\S+)\\]\\s+(\\S+)' --total 40 --pid 1234
"""
from __future__ import annotations

import argparse
import os
import re
import time
from datetime import datetime
from pathlib import Path

# Trọng số các bước trong kế hoạch 8 bước (tổng 100).
WEIGHTS = {1: 5, 2: 45, 3: 5, 4: 25, 5: 14, 6: 3, 7: 1, 8: 2}


def overall(step: int, frac: float) -> float:
    return sum(w for s, w in WEIGHTS.items() if s < step) + WEIGHTS[step] * frac


def alive(pid: int | None) -> bool:
    if pid is None:
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--pattern", required=True)
    ap.add_argument("--total", type=int, required=True)
    ap.add_argument("--pid", type=int)
    ap.add_argument("--every", type=float, default=30)
    a = ap.parse_args()
    a.log.parent.mkdir(parents=True, exist_ok=True)
    pat, t0, last = re.compile(a.pattern), time.time(), -1

    def write(msg):
        with a.log.open("a", encoding="utf8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} | bước {a.step} {a.name} | {msg}\n")

    write(f"bắt đầu theo dõi {a.src.name}, tổng {a.total} đơn vị")
    while True:
        done_proc = not alive(a.pid)
        lines = [m for m in (pat.search(x) for x in a.src.read_text(encoding="utf8", errors="replace").splitlines()) if m]
        n = min(len(lines), a.total)
        if n != last or done_proc:
            cur = " / ".join(lines[-1].groups()) if lines else "-"
            frac = n / a.total
            write(f"vừa xong: {cur} | {n}/{a.total} = {frac:.0%} bước | toàn kế hoạch {overall(a.step, frac):.0f}% "
                  f"| đã chạy {int(time.time() - t0) // 60} phút (tính từ lúc theo dõi)")
            last = n
        if done_proc:
            write("tiến trình đã kết thúc" + ("" if n >= a.total else f" (CHƯA ĐỦ: {n}/{a.total})"))
            break
        time.sleep(a.every)


if __name__ == "__main__":
    main()
