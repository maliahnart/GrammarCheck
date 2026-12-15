"""Chỉ số phụ cho VSEC: Exact Match không phân biệt chữ hoa/thường (sau eval_form), 4 mô hình, và bootstrap
ghép cặp Hybrid − ViT5 (5.000 lượt, seed 2026). Đáp án VSEC giữ cách viết hoa của nguồn (ví dụ "Trung quốc"),
nên đây chỉ là chỉ số phụ; chỉ số chính vẫn là Exact Match phân biệt hoa thường.
Đọc outputs/predictions/{m}__test_vsec.jsonl trong GC_ROOT (mặc định: thư mục repo này).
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


def rows(m):
    return [json.loads(l) for l in open(ROOT / f"outputs/predictions/{m}__test_vsec.jsonl", encoding="utf-8") if l.strip()]


def main():
    out = {"models": {}}
    ci = {}
    for m in MODELS:
        rs = rows(m)
        cs = [int(eval_form(r["final"]) == eval_form(r["target"])) for r in rs]
        ci[m] = [int(eval_form(r["final"]).lower() == eval_form(r["target"]).lower()) for r in rs]
        out["models"][m] = {"n": len(rs), "em_case_sensitive": sum(cs) / len(rs), "em_case_insensitive": sum(ci[m]) / len(rs)}
    sa = load_per_sentence(ROOT / "outputs/predictions/hybrid__test_vsec.jsonl")
    sb = load_per_sentence(ROOT / "outputs/predictions/transformer__test_vsec.jsonl")
    sa = [(ci["hybrid"][i],) + tuple(s[1:]) for i, s in enumerate(sa)]
    sb = [(ci["transformer"][i],) + tuple(s[1:]) for i, s in enumerate(sb)]
    out["hybrid_minus_vit5_case_insensitive"] = paired_bootstrap(sa, sb)
    (ROOT / "outputs/metrics/vsec_case_insensitive.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
