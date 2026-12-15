"""Đánh giá chi tiết theo từng nhóm lỗi ngữ pháp (6 mẫu quy tắc) trên tập độc lập."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate import compute_metrics  # noqa: E402
from vn_text import eval_form, nfc  # noqa: E402

SUBTYPES = [
    "dup_function_word",
    "redundant_conjunction",
    "wrong_conj_pair",
    "redundant_plural_passive",
    "punct_spacing",
    "casing_sentence_punct",
]
MODELS = ["ml", "bilstm", "transformer", "hybrid"]


def main():
    gold_rows = [
        json.loads(line)
        for line in (ROOT / "data/test_independent_real.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {r["id"]: r for r in gold_rows}

    res = {"subtypes": {}, "models": {}}
    for m in MODELS:
        p = ROOT / f"outputs/predictions/{m}__test_independent_real.jsonl"
        preds = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        pred_map = {r["id"]: r for r in preds}

        sub_out = {}
        for sub in SUBTYPES:
            sub_recs = [r for r in gold_rows if r.get("grammar_subtype") == sub]
            sub_preds = [pred_map[r["id"]]["final"] for r in sub_recs]
            sub_raws = [pred_map[r["id"]]["raw"] for r in sub_recs]
            cm = compute_metrics(sub_recs, sub_preds)
            # Với punct_spacing, eval_form() đã tách dấu câu nên cần kiểm tra khớp chuỗi NFC chính xác.
            if sub == "punct_spacing":
                exact = sum(nfc(p_).strip() == nfc(r["target"]).strip() for r, p_ in zip(sub_recs, sub_preds)) / len(sub_recs)
                exact_raw = sum(nfc(p_).strip() == nfc(r["target"]).strip() for r, p_ in zip(sub_recs, sub_raws)) / len(sub_recs)
            else:
                exact = cm["exact_match"]
                exact_raw = sum(eval_form(p_) == eval_form(r["target"]) for r, p_ in zip(sub_recs, sub_raws)) / len(sub_recs)
            sub_out[sub] = {
                "n": len(sub_recs),
                "exact_match": exact,
                "exact_match_raw": exact_raw,
                "wer_before": cm["wer_before"],
                "wer_after": cm["wer_after"],
                "edit_f05": cm["edit_f05"],
            }
        res["models"][m] = sub_out

    for sub in SUBTYPES:
        res["subtypes"][sub] = {
            m: round(res["models"][m][sub]["exact_match"], 4) for m in MODELS
        }
    out_path = ROOT / "outputs/metrics/grammar_breakdown.json"
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res["subtypes"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
