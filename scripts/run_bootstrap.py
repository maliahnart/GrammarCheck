"""Bootstrap ghép cặp (5.000 lượt, seed=2026) trên toàn bộ các tập đánh giá, kể cả VSEC.

Đọc trực tiếp từ outputs/predictions/<model>__<set>.jsonl (dự đoán đã qua lớp bảo toàn `final`),
tính khoảng tin cậy 95% cho ΔExact Match, ΔWER, ΔF0.5 và đếm số câu chỉ A đúng / chỉ B đúng.
Chỉ lưu số đo tổng hợp vào outputs/metrics/bootstrap_results.json (không lưu câu VSEC).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate import _edits  # noqa: E402
from vn_text import edit_distance, eval_form  # noqa: E402

SETS = ["test", "test_vsec", "test_real", "test_independent_real", "test_hard_clean"]
PAIRS = [
    ("bilstm", "ml"),
    ("transformer", "ml"),
    ("hybrid", "ml"),
    ("hybrid", "transformer"),
    ("hybrid", "bilstm"),
    ("bilstm", "transformer"),
]


def load_per_sentence(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    stats = []
    for r in rows:
        src = eval_form(r["input"])
        tgt = eval_form(r["target"])
        hyp = eval_form(r["final"])
        st, tt, ht = src.split(), tgt.split(), hyp.split()
        ge, pe = _edits(st, tt), _edits(st, ht)
        tp = len(ge & pe)
        fp = len(pe - ge)
        fn = len(ge - pe)
        we = edit_distance(ht, tt)
        n_w = max(1, len(tt))
        em = int(hyp == tgt)
        stats.append((em, we, n_w, tp, fp, fn))
    return stats


def paired_bootstrap(stats_a: list, stats_b: list, n_boot: int = 5000, seed: int = 2026) -> dict:
    assert len(stats_a) == len(stats_b)
    n = len(stats_a)
    a = np.asarray(stats_a, dtype=np.float64)  # (N, 6): em, we, n_w, tp, fp, fn
    b = np.asarray(stats_b, dtype=np.float64)

    only_a = int(np.sum((a[:, 0] == 1) & (b[:, 0] == 0)))
    only_b = int(np.sum((a[:, 0] == 0) & (b[:, 0] == 1)))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))

    def metrics_from(arr):
        s = arr[idx].sum(axis=1)  # (B, 6)
        em = s[:, 0] / n
        wer = s[:, 1] / np.maximum(s[:, 2], 1.0)
        tp, fp, fn = s[:, 3], s[:, 4], s[:, 5]
        p = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        r = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        b2 = 0.25
        f05 = np.where(p + r > 0, (1 + b2) * p * r / (b2 * p + r), 0.0)
        return em, wer, f05

    em_a, wer_a, f_a = metrics_from(a)
    em_b, wer_b, f_b = metrics_from(b)

    def ci(diff_arr, point_diff):
        lo, hi = np.percentile(diff_arr, [2.5, 97.5])
        return {
            "diff": float(point_diff),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "significant": bool(lo > 0 or hi < 0),
        }

    def point(arr):
        s = arr.sum(axis=0)
        em = s[0] / n
        wer = s[1] / max(1.0, s[2])
        p = s[3] / (s[3] + s[4]) if (s[3] + s[4]) else 0.0
        r = s[3] / (s[3] + s[5]) if (s[3] + s[5]) else 0.0
        f05 = 1.25 * p * r / (0.25 * p + r) if (p + r) else 0.0
        return em, wer, f05

    pa, pb = point(a), point(b)
    return {
        "n": n,
        "delta_em": ci(em_a - em_b, pa[0] - pb[0]),
        "delta_wer": ci(wer_a - wer_b, pa[1] - pb[1]),
        "delta_f05": ci(f_a - f_b, pa[2] - pb[2]),
        "only_A_correct": only_a,
        "only_B_correct": only_b,
    }


def main():
    pred_dir = ROOT / "outputs/predictions"
    out = {"n_boot": 5000, "seed": 2026, "sets": {}}
    import progress
    total, k = len(SETS) * len(PAIRS), 0
    for s in SETS:
        loaded = {}
        for m in ("ml", "bilstm", "transformer", "hybrid"):
            p = pred_dir / f"{m}__{s}.jsonl"
            if p.exists():
                loaded[m] = load_per_sentence(p)
        out["sets"][s] = {}
        for a, b in PAIRS:
            if a in loaded and b in loaded:
                key = f"{a} - {b}"
                res = paired_bootstrap(loaded[a], loaded[b])
                out["sets"][s][key] = res
                de = res["delta_em"]
                dw = res["delta_wer"]
                print(f"[{s:<21}] {key:<22} ΔEM={de['diff']*100:+.2f}pp [{de['ci95_low']*100:+.2f}, {de['ci95_high']*100:+.2f}] "
                      f"ΔWER={dw['diff']*100:+.2f}pp [{dw['ci95_low']*100:+.2f}, {dw['ci95_high']*100:+.2f}] "
                      f"({res['only_A_correct']}/{res['only_B_correct']})", flush=True)
            k += 1
            progress.emit(f"[bootstrap | {s} | {a} - {b}] {k}/{total} cặp ({k / total:.0%})")
    out_path = ROOT / "outputs/metrics/bootstrap_results.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
