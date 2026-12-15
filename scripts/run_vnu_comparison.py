"""So sánh Trước vs Sau khi sửa lỗi 'VNU' -> 'NỮ' (bảo vệ viết tắt in hoa, mã số, CamelCase).

Đọc snapshot trước khi sửa (`outputs/metrics/vnu_before_snapshot.json`) và đối chiếu với
kết quả sau khi sửa của ML Baseline và Hybrid trên 5 tập + 5 nhóm test_hard_clean + 5 câu probe.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate import compute_metrics  # noqa: E402
from inference import correct_texts  # noqa: E402


def main():
    before = json.loads((ROOT / "outputs/metrics/vnu_before_snapshot.json").read_text(encoding="utf-8"))
    after_all = json.loads((ROOT / "outputs/metrics/all_metrics.json").read_text(encoding="utf-8"))
    ml_sha = hashlib.sha256((ROOT / "models/ml_baseline.pkl").read_bytes()).hexdigest()

    # Tính phân tích theo 5 nhóm trong test_hard_clean cho ML & Hybrid sau khi sửa
    hc_rows = [json.loads(l) for l in (ROOT / "data/test_hard_clean.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    hc_by_cat = {}
    for model_name in ("ml", "hybrid"):
        pred_path = ROOT / f"outputs/predictions/{model_name}__test_hard_clean.jsonl"
        preds = [json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        cats = {}
        for gold, pred in zip(hc_rows, preds):
            c = gold["category"]
            cats.setdefault(c, [0, 0])
            cats[c][0] += int(pred["final"] == gold["target"])
            cats[c][1] += 1
        hc_by_cat[model_name] = {
            k: {"kept": v[0], "total": v[1], "rate": v[0] / v[1]} for k, v in sorted(cats.items())
        }

    # Chạy 5 câu probe thực tế với ML (sau sửa) và Hybrid (sau sửa)
    probe_inputs = [p["input"] for p in before["probes"]]
    ml_probes = correct_texts(probe_inputs, model="ml", preserve_style=True, normalize_abbrev=True)
    hy_probes = correct_texts(probe_inputs, model="hybrid", preserve_style=True, normalize_abbrev=True)
    probes = []
    for old_p, mp, hp in zip(before["probes"], ml_probes, hy_probes):
        probes.append({
            "input": old_p["input"],
            "ml_before": old_p["preserve"],
            "ml_after": mp["output"],
            "hybrid_after": hp["output"],
        })
        print("PROBE:", old_p["input"])
        print("  ML before   :", old_p["preserve"])
        print("  ML after    :", mp["output"])
        print("  Hybrid after:", hp["output"])

    summary = {
        "before_checkpoint_sha256": before["checkpoint_sha256"],
        "after_checkpoint_sha256": ml_sha,
        "sets": {},
        "hard_clean_by_category": {
            "ml_before": before["hard_clean_by_category"],
            "ml_after": hc_by_cat["ml"],
            "hybrid_after": hc_by_cat["hybrid"],
        },
        "probes": probes,
    }
    for s in ["test", "test_vsec", "test_real", "test_independent_real", "test_hard_clean"]:
        b_m = before["sets"][s]["preserve"]
        a_ml = after_all[s]["ml"]["preserve"]
        a_hy = after_all[s]["hybrid"]["preserve"]
        summary["sets"][s] = {
            "ml_before": {"wer_after": b_m["wer_after"], "exact_match": b_m["exact_match"], "clean_kept_rate": b_m["clean_kept_rate"]},
            "ml_after": {"wer_after": a_ml["wer_after"], "exact_match": a_ml["exact_match"], "clean_kept_rate": a_ml["clean_kept_rate"]},
            "hybrid_after": {"wer_after": a_hy["wer_after"], "exact_match": a_hy["exact_match"], "clean_kept_rate": a_hy["clean_kept_rate"]},
        }
    out = ROOT / "outputs/metrics/vnu_before_after.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
