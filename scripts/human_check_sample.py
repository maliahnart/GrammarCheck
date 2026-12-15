"""Kiểm tra mẫu nhãn AI của ViLexNorm bởi người (70 câu, phân tầng).

Tầng (lấy từ frozen/decisions.jsonl của bản AI đã đóng băng):
  S1 bất đồng   : ba AI khác đáp án sửa, hoặc quyết định không phải "error" mà không đồng thuận -> lấy hết
  S2 khác nhãn  : cùng đáp án sửa nhưng khác nhãn chính                                       -> 20 ngẫu nhiên
  S3 đồng thuận : cùng đáp án và cùng nhãn chính (decision = error)                             -> 20 ngẫu nhiên

Người kiểm tra không thấy tầng hay phiếu của AI khác; mỗi người nhận một thứ tự xáo riêng.

  python scripts/human_check_sample.py make  --out <thư mục mới>
  python scripts/human_check_sample.py score --out <thư mục đó>

Báo cáo tỷ lệ xác nhận theo TỪNG tầng: mẫu chủ ý lấy nhiều câu bất đồng nên không cộng gộp thành
"độ chính xác của bộ nhãn". Ước lượng cho cả 190 câu phải gia quyền theo kích thước tầng.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "outputs/vilexnorm_200_01a2794c/ai_review_v1/frozen/decisions.jsonl"
REVIEWERS = ("Lam", "Nam")
SEED = 2026
SIZES = {"S2": 20, "S3": 20}
LABELS_VI = {"spelling": "Chính tả", "diacritic": "Dấu tiếng Việt", "abbreviation": "Viết tắt",
             "informal_variant": "Khẩu ngữ", "casing": "Viết hoa", "punctuation": "Dấu câu",
             "grammar": "Ngữ pháp", "mixed": "Hỗn hợp", "none": "Câu đúng", "exclude": "Loại"}
HEADER = ["ma", "cau_goc", "de_xuat_sua", "dap_an_phu", "nhan_de_xuat",
          "dong_y_sua (Y/N)", "cau_sua_cua_ban (nếu N)", "dong_y_nhan (Y/N)", "nhan_cua_ban (nếu N)", "ghi_chu"]


def stratum(r: dict) -> str:
    a = r["agreement"]
    if not a["answer_unanimous"] or (r["decision"] != "error" and not a["primary_unanimous"]):
        return "S1"
    if r["decision"] != "error":
        return "S3_none"  # 2 câu đúng đồng thuận: ngoài tập chấm, không lấy mẫu
    return "S2" if not a["primary_unanimous"] else "S3"


def strata(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(stratum(r), []).append(r)
    return out


def make(src: Path, out: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font

    rows = [json.loads(line) for line in src.read_text(encoding="utf8").splitlines()]
    groups = strata(rows)
    rng = random.Random(SEED)
    picked = {"S1": sorted(groups["S1"], key=lambda r: r["id"])}
    for s, k in SIZES.items():
        picked[s] = sorted(rng.sample(sorted(groups[s], key=lambda r: r["id"]), k), key=lambda r: r["id"])
    out.mkdir(parents=True, exist_ok=False)
    key = {"seed": SEED, "source": str(src.relative_to(ROOT)),
           "population": {s: len(v) for s, v in groups.items()},
           "sample": {s: [r["id"] for r in v] for s, v in picked.items()}}
    (out / "key_strata.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf8")
    items = [r for v in picked.values() for r in v]
    for i, who in enumerate(REVIEWERS):
        order = items[:]
        random.Random(SEED + 1 + i).shuffle(order)
        wb = Workbook()
        ws = wb.active
        ws.title = "Phieu"
        ws.append(HEADER)
        for r in order:
            label = r["error_type"] if r["decision"] == "error" else r["decision"]
            target = r["target"] if r["decision"] == "error" else ("(giữ nguyên)" if r["decision"] == "none" else "(loại khỏi tập)")
            ws.append([r["id"], r["input"], target, " | ".join(r.get("alt_targets", [])),
                       LABELS_VI.get(label, label), "", "", "", "", ""])
        for c in ws[1]:
            c.font = Font(bold=True)
        for col, w in zip("ABCDEFGHIJ", (10, 50, 50, 30, 16, 12, 40, 12, 16, 30)):
            ws.column_dimensions[col].width = w
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        wb.save(out / f"Phieu_kiem_tra_{who}.xlsx")
    (out / "HUONG_DAN.md").write_text(
        "# Hướng dẫn kiểm tra 70 câu\n\n"
        "Mỗi người làm ĐỘC LẬP trên phiếu của mình, không trao đổi trước khi nộp.\n\n"
        "- `dong_y_sua`: Y nếu câu đề xuất là một cách chuẩn hoá chấp nhận được của câu gốc "
        "(giữ nghĩa, không thêm/bớt ý), N nếu không. Nếu N, viết câu đúng vào cột kế bên.\n"
        "- `dong_y_nhan`: Y nếu nhãn đề xuất là loại lỗi chính đúng. Nếu N, ghi nhãn đúng "
        "(Chính tả, Dấu tiếng Việt, Viết tắt, Khẩu ngữ, Viết hoa, Dấu câu, Ngữ pháp, Hỗn hợp, Câu đúng, Loại).\n"
        "- Không sửa cột A–E. Không xem tệp key_strata.json.\n", encoding="utf8")
    print(json.dumps({s: len(v) for s, v in picked.items()}), "->", out)


def _yn(v) -> bool | None:
    v = str(v or "").strip().upper()
    return True if v.startswith("Y") else False if v.startswith("N") else None


def _kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(left[k] * right[k] for k in left) / (n * n)
    po = sum(a == b for a, b in pairs) / n
    return (po - pe) / (1 - pe) if pe < 1 else None


def score(out: Path) -> None:
    from openpyxl import load_workbook

    key = json.loads((out / "key_strata.json").read_text(encoding="utf8"))
    where = {i: s for s, ids in key["sample"].items() for i in ids}
    answers = {}
    for who in REVIEWERS:
        ws = load_workbook(out / f"Phieu_kiem_tra_{who}.xlsx").active
        answers[who] = {r[0]: (_yn(r[5]), _yn(r[7])) for r in ws.iter_rows(min_row=2, values_only=True) if r[0]}
        missing = [i for i in where if answers[who].get(i, (None, None))[0] is None]
        if missing:
            raise SystemExit(f"{who} chưa điền dong_y_sua cho {len(missing)} câu, ví dụ {missing[:3]}")
    report = {"by_stratum": {}, "inter_rater": {}}
    for s, ids in key["sample"].items():
        res = {"n": len(ids), "population": key["population"][s]}
        for who in REVIEWERS:
            fix = [answers[who][i][0] for i in ids]
            lab = [answers[who][i][1] for i in ids if answers[who][i][1] is not None]
            res[who] = {"answer_confirmed": sum(fix) / len(fix), "label_confirmed": sum(lab) / len(lab) if lab else None}
        both = [answers["Lam"][i][0] and answers["Nam"][i][0] for i in ids]
        res["answer_confirmed_by_both"] = sum(both) / len(both)
        report["by_stratum"][s] = res
    ids = list(where)
    for field, idx in (("answer", 0), ("label", 1)):
        pairs = [(answers["Lam"][i][idx], answers["Nam"][i][idx]) for i in ids
                 if None not in (answers["Lam"][i][idx], answers["Nam"][i][idx])]
        report["inter_rater"][field] = {"n": len(pairs), "agreement": sum(a == b for a, b in pairs) / len(pairs) if pairs else None,
                                        "kappa": _kappa(pairs)}
    # Ước lượng cho 198 câu thuộc S1–S3 (gồm cả 8 câu loại/giữ nguyên bất đồng ở S1): gia quyền theo kích thước tầng.
    pop = {s: key["population"][s] for s in key["sample"]}
    w = sum(pop.values())
    report["weighted_answer_confirmed_both"] = sum(pop[s] * report["by_stratum"][s]["answer_confirmed_by_both"] for s in pop) / w
    report["note"] = "Mẫu phân tầng có chủ đích; dùng số theo từng tầng hoặc số gia quyền, không dùng trung bình thô 70 câu."
    (out / "human_check_result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("make", "score"))
    ap.add_argument("--src", type=Path, default=DEFAULT)
    ap.add_argument("--out", type=Path, default=DEFAULT.parents[2] / "human_check_v1")
    a = ap.parse_args()
    make(a.src, a.out) if a.cmd == "make" else score(a.out)
