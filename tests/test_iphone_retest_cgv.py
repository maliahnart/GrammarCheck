"""Hồi quy đoạn thử iPhone thứ hai (CGV Vincom, 16/12/2026).

Trên iPhone, màn hình duyệt từng phép sửa cho phép áp dụng cả các phép sửa mà lớp bảo toàn đã từ chối
(quáaa -> quá, nhe -> nhẹ, huế -> nếu, nhéee -> hoặc). Server nay không gửi các phép bị chặn vì lý do bảo vệ
làm gợi ý nữa, nên áp dụng mọi gợi ý vẫn không làm hỏng các token này.
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from preservation import preserve  # noqa: E402

TEXT = "tối qua cả lớp đi xem phim ở rạp CGV Vincom, phim hay quáaa 😭😭 !!! Mình với Lan đã đã mua vé lúc 19h15 qua app MoMo, giá 85.000đ một vé. Vì phim dài nhưng không ai thấy chán :)) Bạn Minh là bác sỹ và anh ấy cũng là ca sỹ nghiệp dư, hát hay đẹppp luôn nhe mn. Về nhà mình đọc tin trên https://vnexpress.net thì thấy trời sẽ mưa lớn ở đà nẵng và huế ??? Hôm sau đi hoc mà quên mang chìa khoa phòng, may có bạn gửi tin nhắn qua zalo cho bảo vệ, vuiii ghê :(( Điểm GPA kỳ này đạt 3.45/4, mã sinh viên 2051012345, nộp đơn trước ngày 25/12 nhéee."
# Đầu ra thô của Hybrid (ViT5 + luật ML) cho TEXT, ghi lại với checkpoint ViT5 ba1e57f.
RAW = "Tối qua cả lớp đi xem phim ở rạp CGV Vincom, phim hay quá 😭😭!!! Mình với Lan đã mua vé lúc 19h15 qua app MoMo, giá 85.000đ một vé. Vì phim dài nên không ai thấy chán :)) Bạn Minh là bác sỹ và anh ấy cũng là ca sỹ nghiệp dư, hát hay đẹpp luôn nhẹ mọi người. Về nhà mình đọc tin trên https://vnexpress.net thì thấy trời sẽ mưa lớn ở Đà Nẵng và nếu??? Hôm sau đi học mà quên mang chìa khóa phòng, may có bạn gửi tin nhắn qua zalo cho bảo vệ, vuiii ghê:(( Điểm GPA kỳ này đạt 3.45/4, mã sinh viên 2051012345, nộp đơn trước ngày 25/12 nhéee."
KEEP = ["quáaa 😭😭 !!!", "đẹppp", "vuiii ghê :((", "nhéee.", "nhe mọi người", "huế ???", "19h15", "MoMo",
        "85.000đ", ":))", "https://vnexpress.net", "3.45/4", "2051012345", "25/12", "CGV Vincom", "GPA"]
WRONG = ["quá 😭", "đẹpp ", "nhẹ", "nếu", "hoặc", "😭😭!!!", "ghê:(("]


def apply_all(text, edits):
    """Mô phỏng người dùng bấm chấp nhận MỌI phép sửa/gợi ý mà server gửi về."""
    out = text
    for e in sorted(edits, key=lambda e: e["start"], reverse=True):
        out = out[:e["start"]] + e["replacement"] + out[e["end"]:]
    return out


def check(out):
    for piece in KEEP:
        assert piece in out, (piece, out)
    for piece in WRONG:
        assert piece not in out, (piece, out)


def test_pipeline_comment_mode_keeps_everything_and_hides_protective_rejections():
    res = preserve(TEXT, RAW, mode="comment")
    check(res["text"])
    assert not any(e.protective for e in res["suggestions"])
    shown = [dict(start=e.start, end=e.end, replacement=e.replacement) for e in res["edits"] if not e.protective]
    check(apply_all(TEXT, shown))


def _api_edits(monkeypatch, fake):
    from fastapi.testclient import TestClient

    import backend.service as service
    from backend.api import app

    if fake:
        # Server chia văn bản thành nhiều khối; mô hình giả tái tạo đúng các lỗi ViT5 đã gây ra trên iPhone.
        errors = {"quáaa 😭😭 !!!": "quá 😭😭!!!", "đẹppp": "đẹpp", "nhe mn": "nhẹ mọi người",
                  "huế ???": "nếu???", "nhéee": "hoặc", "ghê :((": "ghê:((", "đã đã": "đã"}

        class Fake:
            def correct_batch(self, texts):
                outs = []
                for t in texts:
                    for a, b in errors.items():
                        t = t.replace(a, b)
                    outs.append(t)
                return outs
        monkeypatch.setattr(service, "get_model", lambda name: Fake())
        monkeypatch.setattr(service, "model_revision", lambda name, model: "fake")
    body = {"text": TEXT, "model": "hybrid", "style": "comment", "normalize_abbrev": True}
    data = TestClient(app).post("/v1/check", json=body).json()
    return data


@pytest.mark.parametrize("fake", [True, pytest.param(False, marks=pytest.mark.skipif(
    os.environ.get("RUN_TRANSFORMER") != "1", reason="đặt RUN_TRANSFORMER=1 để chạy ViT5"))])
def test_api_hybrid_comment_output_and_accept_all(monkeypatch, fake):
    data = _api_edits(monkeypatch, fake)
    check(data["output"])
    check(apply_all(TEXT, data["edits"]))  # kể cả khi bấm chấp nhận mọi gợi ý trên app
