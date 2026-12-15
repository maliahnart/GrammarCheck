"""Chia kiểm tra thủ công 70 mục ViLexNorm cho 3 thành viên, mỗi mục do đúng 2 người duyệt.

Giữ nguyên mẫu 70 mục trong human_check_v1/key_strata.json (S1 30, S2 20, S3 20). Mỗi mục được giao cho
một cặp (Thuận–Lâm, Thuận–Nam, Lâm–Nam) theo vòng trong từng tầng, nên ba cặp có số mục gần bằng nhau
(23/23/24) và mỗi cặp có đủ ba tầng. Phiếu chỉ có câu gốc, câu đề xuất, đáp án phụ, nhãn đề xuất và danh
sách nhãn; không có tầng, phiếu A/B/C, ghi chú phân xử hay kết quả của các lượt AI khác. Mỗi phiếu có thứ
tự xáo riêng.

  python scripts/human_check_split3.py make  [--out outputs/vilexnorm_200_01a2794c/human_check_v1]
  python scripts/human_check_split3.py score [--out ...]

score: độ đồng thuận (tỷ lệ trùng, kappa Cohen) theo từng cặp trên các mục chung, tỷ lệ xác nhận đáp án
đã đóng băng theo từng tầng và từng người, và danh sách bất đồng cần phân xử. Bất đồng của một mục do
thành viên KHÔNG duyệt mục đó phân xử.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from human_check_sample import DEFAULT, HEADER, LABELS_VI, _kappa, _yn  # noqa: E402

MEMBERS = ("Thuan", "Lam", "Nam")
NAMES = {"Thuan": "Nguyễn Phúc Thuận", "Lam": "Trần Hải Lâm", "Nam": "Phạm Thành Nam"}
PAIRS = (("Lam", "Nam"), ("Thuan", "Lam"), ("Thuan", "Nam"))
SEED = 2026
OPTIONS = ", ".join(LABELS_VI.values())


def assign(key: dict) -> dict[str, list[str]]:
    rng = random.Random(SEED)
    out, k = {}, 0
    for s in ("S1", "S2", "S3"):
        ids = sorted(key["sample"][s])
        rng.shuffle(ids)
        for i in ids:
            out[i] = list(PAIRS[k % 3])
            k += 1
    return out


def make(src: Path, out: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    key = json.loads((out / "key_strata.json").read_text(encoding="utf8"))
    rows = {r["id"]: r for r in map(json.loads, src.read_text(encoding="utf8").splitlines())}
    who_does = assign(key)
    for i, who in enumerate(MEMBERS):
        dst = out / f"Phieu_kiem_tra_{who}.xlsx"
        if dst.exists():
            raise SystemExit(f"{dst} đã tồn tại; chuyển phiếu cũ đi trước khi tạo lại.")
        items = sorted(x for x, pair in who_does.items() if who in pair)
        random.Random(SEED + 10 + i).shuffle(items)
        wb = Workbook()
        ws = wb.active
        ws.title = "Phieu"
        ws.append(HEADER)
        for x in items:
            r = rows[x]
            label = r["error_type"] if r["decision"] == "error" else r["decision"]
            target = r["target"] if r["decision"] == "error" else ("(giữ nguyên)" if r["decision"] == "none" else "(loại khỏi tập)")
            ws.append([r["id"], r["input"], target, " | ".join(r.get("alt_targets", [])),
                       LABELS_VI.get(label, label), "", "", "", "", ""])
        yn = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
        lab = DataValidation(type="list", formula1='"' + ",".join(LABELS_VI.values()) + '"', allow_blank=True)
        ws.add_data_validation(yn)
        ws.add_data_validation(lab)
        yn.add(f"F2:F{len(items) + 1}")
        yn.add(f"H2:H{len(items) + 1}")
        lab.add(f"I2:I{len(items) + 1}")
        for c in ws[1]:
            c.font = Font(bold=True)
        for col, w in zip("ABCDEFGHIJ", (10, 50, 50, 30, 16, 12, 40, 12, 16, 30)):
            ws.column_dimensions[col].width = w
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        info = wb.create_sheet("Thong_tin")
        info.append(["Người kiểm tra", NAMES[who]])
        info.append(["Số mục", len(items)])
        info.append(["Nhãn hợp lệ", OPTIONS])
        info.append(["Lưu ý", "Làm độc lập, không trao đổi trước khi nộp, không xem key_strata.json hay kết quả AI."])
        wb.save(dst)
    plan = {"seed": SEED, "members": NAMES, "assignment": who_does,
            "per_member": {m: sum(m in p for p in who_does.values()) for m in MEMBERS},
            "per_pair": {"-".join(p): sum(tuple(v) == p for v in who_does.values()) for p in PAIRS},
            "per_pair_stratum": {"-".join(p): dict(Counter(s for s, ids in key["sample"].items() for x in ids
                                                       if tuple(who_does[x]) == p)) for p in PAIRS},
            "arbiter": {x: next(m for m in MEMBERS if m not in p) for x, p in who_does.items()},
            "not_blind": {"Thuan": "Đã xem nhãn AI và kết quả các lượt AI trước khi duyệt."}}
    (out / "phan_cong_3_thanh_vien.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf8")
    (out / "HUONG_DAN.md").write_text(
        "# Hướng dẫn kiểm tra 70 mục (3 thành viên)\n\n"
        "Mỗi mục do 2 trong 3 thành viên duyệt. Thuận 46 mục, Lâm 47 mục, Nam 47 mục.\n"
        "Mỗi người làm ĐỘC LẬP trên phiếu của mình, không trao đổi trước khi nộp.\n\n"
        "- `dong_y_sua`: Y nếu câu đề xuất là một cách chuẩn hoá chấp nhận được của câu gốc "
        "(giữ nghĩa, không thêm/bớt ý), N nếu không. Nếu N, viết câu đúng vào cột kế bên.\n"
        f"- `dong_y_nhan`: Y nếu nhãn đề xuất là loại lỗi chính đúng. Nếu N, ghi nhãn đúng ({OPTIONS}).\n"
        "- Không sửa cột A–E. Không xem key_strata.json, phan_cong_3_thanh_vien.json hay kết quả AI.\n"
        "- Bất đồng của một mục do thành viên không duyệt mục đó phân xử.\n", encoding="utf8")
    print(json.dumps({k: plan[k] for k in ("per_member", "per_pair", "per_pair_stratum")}, ensure_ascii=False))


def score(out: Path) -> None:
    from openpyxl import load_workbook

    key = json.loads((out / "key_strata.json").read_text(encoding="utf8"))
    plan = json.loads((out / "phan_cong_3_thanh_vien.json").read_text(encoding="utf8"))
    where = {x: s for s, ids in key["sample"].items() for x in ids}
    ans = {}
    for who in MEMBERS:
        ws = load_workbook(out / f"Phieu_kiem_tra_{who}.xlsx")["Phieu"]
        ans[who] = {r[0]: (_yn(r[5]), _yn(r[7]), r[6], r[8]) for r in ws.iter_rows(min_row=2, values_only=True) if r[0]}
        missing = [x for x in ans[who] if ans[who][x][0] is None]
        if missing:
            raise SystemExit(f"{NAMES[who]} chưa điền dong_y_sua cho {len(missing)} mục, ví dụ {missing[:3]}")
    rep = {"pairs": {}, "frozen_confirmed": defaultdict(dict), "disagreements": [],
           "note": "Phiếu của Thuận không mù vì Thuận đã xem nhãn AI."}
    for a, b in PAIRS:
        ids = [x for x, p in plan["assignment"].items() if tuple(p) == (a, b)]
        res = {"n": len(ids)}
        for field, k in (("answer", 0), ("label", 1)):
            pr = [(ans[a][x][k], ans[b][x][k]) for x in ids if None not in (ans[a][x][k], ans[b][x][k])]
            res[field] = {"n": len(pr), "agreement": sum(p == q for p, q in pr) / len(pr) if pr else None,
                          "kappa": _kappa(pr)}
        rep["pairs"][f"{a}-{b}"] = res
        for x in ids:
            if ans[a][x][:2] != ans[b][x][:2]:
                rep["disagreements"].append({"id": x, "stratum": where[x], a: ans[a][x], b: ans[b][x],
                                             "arbiter": plan["arbiter"][x]})
    for s, ids in key["sample"].items():
        for who in MEMBERS:
            mine = [ans[who][x] for x in ids if x in ans[who]]
            lab = [v[1] for v in mine if v[1] is not None]
            rep["frozen_confirmed"][s][who] = {"n": len(mine), "answer": sum(v[0] for v in mine) / len(mine) if mine else None,
                                               "label": sum(lab) / len(lab) if lab else None}
        both = [all(ans[m][x][0] for m in plan["assignment"][x]) for x in ids]
        rep["frozen_confirmed"][s]["both_reviewers_answer"] = sum(both) / len(both)
    (out / "human_check_result_3tv.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("make", "score"))
    ap.add_argument("--src", type=Path, default=DEFAULT)
    ap.add_argument("--out", type=Path, default=DEFAULT.parents[2] / "human_check_v1")
    a = ap.parse_args()
    make(a.src, a.out) if a.cmd == "make" else score(a.out)
