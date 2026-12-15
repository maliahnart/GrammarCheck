"""Bóc tách cơ chế bảo vệ thực thể (sửa lỗi "VNU" -> "NỮ") trên CÙNG MỘT checkpoint.

Chỉ bật/tắt `vn_text.ENTITY_PROTECTION` (khoá viết tắt in hoa, mã có chữ số, CamelCase), giữ nguyên
checkpoint, môi trường, lớp bảo toàn và dữ liệu. Nhờ vậy chênh lệch "trước/sau" chỉ do cơ chế bảo vệ,
không lẫn với việc đổi checkpoint như bảng trước/sau cũ.

Đầu ra:
  outputs/ablation/entity_protection/<model>__<set>__<on|off>.jsonl   (dự đoán từng câu; VSEC không commit)
  outputs/metrics/entity_protection_ablation.json                       (số đo + bootstrap on - off)

Chạy:  python scripts/ablation_entity_protection.py --models ml hybrid
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import vn_text  # noqa: E402
from evaluate import compute_metrics  # noqa: E402
from inference import get_model, load_config  # noqa: E402
from preservation import preserve  # noqa: E402
import progress  # noqa: E402
from run_bootstrap import load_per_sentence, paired_bootstrap  # noqa: E402

SETS = ["test", "test_vsec", "test_real", "test_independent_real", "test_hard_clean"]
KEYS = ("exact_match", "wer_after", "edit_f05", "clean_kept_rate")
PROBES = [
    "Calhoun đã đổi tdên VNU thành Học viện Khoa học Tự nhiên năm 2007",
    "Sinh viên VNU tham gia cuộc thi nghiên cứu khoa học cấp bộ năm 2026.",
    "Tài liệu kỹ thuật ghi chú trạng thái cập nhật là TBA trước ngày 15/12.",
    "Hệ thống NLP sử dụng API chuẩn REST qua giao thức HTTP và định dạng JSON.",
    "Máy chủ dùng TLS 1.3 và báo cáo chỉ số F0.5 tại https://example.com/bao-cao.",
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_one(model, recs, label="probe"):
    with progress.track(label, len(recs)):
        raws = model.correct_batch([r["input"] for r in recs])
    return raws, [preserve(r["input"], p)["text"] for r, p in zip(recs, raws)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=["ml", "hybrid"], choices=["ml", "bilstm", "transformer", "hybrid"])
    ap.add_argument("--sets", nargs="+", default=SETS, choices=SETS)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config()
    out_dir = ROOT / "outputs/ablation/entity_protection"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"checkpoint_sha256": {"ml": sha(ROOT / cfg["ml"]["model_path"])},
              "note": "Cùng checkpoint, chỉ bật/tắt vn_text.ENTITY_PROTECTION.", "sets": {}, "probes": {}}
    sets = [s for s in args.sets if (ROOT / f"data/{s}.jsonl").exists()]
    report["skipped_sets"] = sorted(set(args.sets) - set(sets))
    sizes = {s: sum(1 for _ in open(ROOT / f"data/{s}.jsonl", encoding="utf-8")) for s in sets}
    progress.start_step(len(args.models) * 2 * (sum(sizes.values()) + len(PROBES)))
    for name in args.models:
        model = get_model(name, args.device)
        for s in sets:
            recs = [json.loads(line) for line in open(ROOT / f"data/{s}.jsonl", encoding="utf-8")]
            res = {}
            for state in ("on", "off"):
                vn_text.ENTITY_PROTECTION = state == "on"
                try:
                    raws, finals = run_one(model, recs, f"{name} | {s} | {state}")
                finally:
                    vn_text.ENTITY_PROTECTION = True
                path = out_dir / f"{name}__{s}__{state}.jsonl"
                with open(path, "w", encoding="utf-8") as f:
                    for r, p, q in zip(recs, raws, finals):
                        f.write(json.dumps({"id": r["id"], "input": r["input"], "target": r["target"], "raw": p,
                                            "final": q, "category": r.get("category")}, ensure_ascii=False) + "\n")
                met = compute_metrics(recs, finals)
                res[state] = {k: met[k] for k in KEYS}
                if s == "test_hard_clean":
                    by_cat: dict[str, list[int]] = {}
                    for r, q in zip(recs, finals):
                        c = by_cat.setdefault(r.get("category", "?"), [0, 0])
                        c[0] += int(q == r["target"])  # so khớp nguyên văn, không chuẩn hoá khoảng trắng
                        c[1] += 1
                    res[state]["verbatim_kept_by_category"] = {k: f"{a}/{b}" for k, (a, b) in sorted(by_cat.items())}
                res[state]["changed_sentences"] = sum(q != r["input"] for r, q in zip(recs, finals))
            on = load_per_sentence(out_dir / f"{name}__{s}__on.jsonl")
            off = load_per_sentence(out_dir / f"{name}__{s}__off.jsonl")
            res["on_minus_off"] = paired_bootstrap(on, off)
            report["sets"].setdefault(s, {})[name] = res
            print(f"[{s}] {name}: on {res['on']['exact_match']:.4f} / off {res['off']['exact_match']:.4f}", flush=True)
        report["probes"][name] = {}
        for state in ("on", "off"):
            vn_text.ENTITY_PROTECTION = state == "on"
            try:
                _, finals = run_one(model, [{"input": p} for p in PROBES], f"{name} | probes | {state}")
            finally:
                vn_text.ENTITY_PROTECTION = True
            report["probes"][name][state] = finals
    out = ROOT / "outputs/metrics/entity_protection_ablation.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
