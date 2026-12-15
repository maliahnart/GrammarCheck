"""Đọc phiếu ViLexNorm, tính đồng thuận rồi đóng băng bản phân xử. Xem docs/SOCIAL_EVAL.md."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from social_eval import LABELS, SKIP, agreement, boundaries, references, relaxed, same_answer

DEFAULT = ROOT / "outputs/vilexnorm_200_01a2794c"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cells(path):
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise SystemExit("Thiếu openpyxl. Cài bằng python -m pip install 'openpyxl>=3.1,<4'") from exc
    book = load_workbook(path, read_only=True, data_only=False)
    try:
        for row in book.active.iter_rows(min_row=8, min_col=2, max_col=11, values_only=True):
            if any(v is not None for v in row):
                yield ["" if v is None else str(v).strip() for v in row]
    finally:
        book.close()


def split_alts(notes):
    lines = [s.strip()[3:] for s in notes.splitlines() if s.strip().startswith("ĐA:")]
    return [t.strip() for line in lines for t in line.split("||") if t.strip()]


def labels(text):
    names = [s.strip() for s in text.split(",") if s.strip()]
    if not names or any(s not in LABELS for s in names):
        raise ValueError(f"Nhãn không hợp lệ {text!r}")
    types = list(dict.fromkeys(LABELS[s] for s in names))
    if ((set(types) & SKIP and len(types) != 1) or "mixed" in types[1:]
            or (types[0] == "mixed" and len(types) < 4)):
        raise ValueError(f"Kiểm tra lại nhãn bổ sung {text!r}")
    return types


def check_target(record):
    kind = record["error_type"]
    if kind == "exclude":
        return
    if kind == "none":
        if record["input"] != record["target"]:
            raise ValueError(f"{record['id']} cần chép nguyên văn câu đúng")
        return
    for answer in references(record):
        if relaxed(answer) == relaxed(record["input"]):
            raise ValueError(f"{record['id']} chỉ thay đổi định dạng đầu hoặc cuối câu")
        if boundaries(answer) != boundaries(record["input"]):
            raise ValueError(f"{record['id']} kiểm tra chữ đầu và dấu kết câu theo mục 3.1")


def read_reviews(draft, paths):
    reviews, pending = {}, {}
    for who, path in paths.items():
        expected = {k for k, t in draft.items() if who in t["assigned_reviewers"]}
        seen, reviews[who] = set(), {}
        for key, src, target, kind, extra, notes, *_ in cells(path):
            if key not in expected or key in seen or src != draft[key]["input"]:
                raise ValueError(f"{path.name} sai mã hoặc câu gốc {key}")
            seen.add(key)
            if not kind or (kind != "Loại" and not target) or (kind == "Loại" and not notes):
                continue
            types = labels(f"{kind},{extra}")
            record = dict(id=key, input=src, target=target, alt_targets=split_alts(notes),
                          error_type=types[0], error_types=types)
            check_target(record)
            reviews[who][key] = record
        if seen != expected:
            raise ValueError(f"{path.name} thiếu {len(expected - seen)} dòng")
        pending[who] = sorted(expected - reviews[who].keys())
    return reviews, pending


def adjudicate(draft, reviews, decisions):
    final, seen = [], set()
    for key, src, _, _, _, decision, target, tags, reason, alternatives in decisions:
        if key not in draft or key in seen or src != draft[key]["input"]:
            raise ValueError(f"Mã hoặc câu gốc sai ở bảng phân xử {key}")
        seen.add(key)
        who = draft[key]["assigned_reviewers"]
        a, b = (reviews[w][key] for w in who)
        same = same_answer(a, b)
        same_type = a["error_type"] == b["error_type"] and set(a["error_types"]) == set(b["error_types"])
        if decision not in {"Giữ", "Sửa", "Loại"}:
            raise ValueError(f"{key} chưa chốt quyết định")
        if (not same_type or same is False or decision == "Sửa") and not reason:
            raise ValueError(f"{key} cần ghi lý do phân xử ở J")
        if decision == "Loại":
            continue
        if not target or not tags:
            raise ValueError(f"{key} cần câu cuối ở H và nhãn cuối ở I")
        if a["error_type"] in SKIP and b["error_type"] in SKIP and not reason:
            raise ValueError(f"{key} hai người cùng loại, cần ghi lý do giữ lại ở J")
        types = labels(tags)
        if types[0] in SKIP:
            raise ValueError(f"{key} câu đúng hoặc loại không thuộc tập lỗi")
        if not reason and (target != a["target"] or set(types) != set(a["error_types"]) or
                           types[0] != a["error_type"]):
            raise ValueError(f"{key} cần giải thích thay đổi ở J")
        alt = list(dict.fromkeys(t.strip() for t in alternatives.split("||") if t.strip() and t.strip() != target))
        submitted = {ref for r in (a, b) if r["error_type"] not in SKIP for ref in references(r)}
        if submitted != {target, *alt} and not reason:
            raise ValueError(f"{key} xác nhận các đáp án ở K hoặc ghi lý do thay đổi ở J")
        record = {k: draft[key][k] for k in ("id", "input", "style", "source", "source_split",
                                             "source_id", "source_row", "assigned_reviewers") if k in draft[key]}
        record.update(target=target, alt_targets=alt, error_type=types[0], error_types=types,
                      review_status="adjudicated",
                      agreement={"answer": same, "labels": same_type, "reason": reason})
        check_target(record)
        final.append(record)
    if seen != set(draft) or not final:
        raise ValueError("Thiếu dòng phân xử hoặc không có câu lỗi được giữ")
    return final


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--forms", nargs=3, type=Path, metavar=("A", "B", "C"))
    p.add_argument("--freeze", type=Path, metavar="BANG_PHAN_XU")
    args = p.parse_args()
    folder = args.folder
    source = folder / "social_200_draft.jsonl"
    records = [json.loads(line) for line in source.read_text(encoding="utf8").splitlines()]
    draft = {r["id"]: r for r in records}
    if not draft or len(draft) != len(records) or any(
        len(r["assigned_reviewers"]) != 2 or len(set(r["assigned_reviewers"]) & set("ABC")) != 2
        for r in records
    ):
        raise ValueError("Kiểm tra lại ID và phân công")
    if sha(source) != json.loads((folder / "audit.json").read_text(encoding="utf8"))["data_sha256"]:
        raise ValueError("Bản gốc khác audit.json")
    paths = dict(zip("ABC", args.forms or [folder / f"Phieu_{c}.xlsx" for c in "ABC"]))
    reviews, pending = read_reviews(draft, paths)
    report = {"pending": pending, "pairs": agreement(reviews),
              "forms_sha256": {k: sha(v) for k, v in paths.items()}}
    print("Số lượt còn thiếu", {k: len(v) for k, v in pending.items()})
    print(json.dumps(report["pairs"], ensure_ascii=False, indent=2))
    if not args.freeze:
        (folder / "agreement_preview.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        return
    if any(pending.values()):
        p.error("Còn phiếu chưa hoàn thành, chưa thể đóng băng.")
    final = adjudicate(draft, reviews, cells(args.freeze))
    dest = folder / "frozen"
    dest.mkdir(exist_ok=False)
    path = dest / "social_final.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final), encoding="utf8")
    report.update(status="frozen", data_sha256=sha(path), n=len(final), draft_sha256=sha(source),
                  decisions_sha256=sha(args.freeze), excluded=sorted(set(draft) - {r["id"] for r in final}))
    (dest / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(path, report["data_sha256"])


if __name__ == "__main__":
    main()
