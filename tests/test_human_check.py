import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
openpyxl = pytest.importorskip("openpyxl")
import human_check_sample as h  # noqa: E402


def row(i, answer=True, primary=True, decision="error"):
    return {"id": f"X-{i:03d}", "input": f"cau {i}", "target": f"câu {i}", "alt_targets": [],
            "error_type": "diacritic", "decision": decision,
            "agreement": {"answer_unanimous": answer, "primary_unanimous": primary}}


def test_strata_make_and_score(tmp_path, monkeypatch):
    rows = ([row(i, answer=False, primary=False) for i in range(5)] + [row(10, False, False, "exclude")]
            + [row(i, True, False) for i in range(20, 50)] + [row(i) for i in range(50, 90)]
            + [row(99, decision="none")])
    assert {k: len(v) for k, v in h.strata(rows).items()} == {"S1": 6, "S2": 30, "S3": 40, "S3_none": 1}
    src = tmp_path / "decisions.jsonl"
    src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    monkeypatch.setattr(h, "ROOT", tmp_path)
    out = tmp_path / "hc"
    h.make(src, out)
    with pytest.raises(FileExistsError):
        h.make(src, out)
    key = json.loads((out / "key_strata.json").read_text())
    assert [len(key["sample"][s]) for s in ("S1", "S2", "S3")] == [6, 20, 20]
    orders = []
    for who in h.REVIEWERS:
        wb = openpyxl.load_workbook(out / f"Phieu_kiem_tra_{who}.xlsx")
        ws = wb.active
        orders.append([r[0].value for r in ws.iter_rows(min_row=2)])
        for r in ws.iter_rows(min_row=2):
            r[5].value = "N" if (who == "Nam" and r[0].value in key["sample"]["S1"]) else "Y"
            r[7].value = "Y"
        wb.save(out / f"Phieu_kiem_tra_{who}.xlsx")
    assert orders[0] != orders[1] and sorted(orders[0]) == sorted(orders[1])
    h.score(out)
    res = json.loads((out / "human_check_result.json").read_text())
    assert res["by_stratum"]["S1"]["Lam"]["answer_confirmed"] == 1
    assert res["by_stratum"]["S1"]["answer_confirmed_by_both"] == 0
    assert res["by_stratum"]["S3"]["answer_confirmed_by_both"] == 1
    assert res["inter_rater"]["answer"]["n"] == 46
