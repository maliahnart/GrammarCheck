"""Số liệu bổ sung cho báo cáo: (1) tỷ lệ giữ câu đúng trên tập tự soạn tính trên các câu đúng thật
(input == target nguyên văn); (2) VSEC theo 4 phạm vi với bootstrap ghép cặp Hybrid − ViT5 (5.000 lượt, seed 2026).
Đọc dự đoán đã lưu trong outputs/predictions/ của thư mục GC_ROOT (mặc định: thư mục repo này).
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("GC_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_bootstrap import load_per_sentence, paired_bootstrap  # noqa: E402
from vn_text import eval_form  # noqa: E402

MODELS = ["ml", "bilstm", "transformer", "hybrid"]
read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main():
    out = {"independent_clean": {}, "vsec_scopes": {}}
    for m in MODELS:
        rows = read(ROOT / f"outputs/predictions/{m}__test_independent_real.jsonl")
        true_clean = [r for r in rows if r["input"] == r["target"]]
        eval_clean = [r for r in rows if eval_form(r["input"]) == eval_form(r["target"])]
        kept = lambda xs: sum(eval_form(r["final"]) == eval_form(r["target"]) for r in xs)
        out["independent_clean"][m] = {"n_true_clean": len(true_clean), "kept_true_clean": kept(true_clean),
                                       "n_eval_clean": len(eval_clean), "kept_eval_clean": kept(eval_clean)}
    vit = read(ROOT / "outputs/predictions/transformer__test_vsec.jsonl")
    hyb = read(ROOT / "outputs/predictions/hybrid__test_vsec.jsonl")
    sa = load_per_sentence(ROOT / "outputs/predictions/hybrid__test_vsec.jsonl")
    sb = load_per_sentence(ROOT / "outputs/predictions/transformer__test_vsec.jsonl")
    err = [r["input"] != r["target"] for r in vit]
    scopes = {"all_1000": range(1000), "erroneous_800": [i for i in range(1000) if err[i]],
              "unused_201_1000": range(200, 1000), "erroneous_unused": [i for i in range(200, 1000) if err[i]]}
    for name, idx in scopes.items():
        idx = list(idx)
        em = lambda rs: sum(eval_form(rs[i]["final"]) == eval_form(rs[i]["target"]) for i in idx) / len(idx)
        bs = paired_bootstrap([sa[i] for i in idx], [sb[i] for i in idx])
        out["vsec_scopes"][name] = {"n": len(idx), "em_vit5": em(vit), "em_hybrid": em(hyb), "hybrid_minus_vit5": bs}
    dst = ROOT / "outputs/metrics/report5_extra.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    main()
