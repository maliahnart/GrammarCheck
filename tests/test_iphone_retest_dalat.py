"""Hồi quy đoạn thử iPhone thứ ba (Đà Lạt, 16/12/2026).

ViT5 đổi "Tụi mình" thành "Bọn mình" (thay đại từ khẩu ngữ hợp lệ bằng từ khác). Lớp bảo toàn trước đây chỉ
từ chối mềm (gợi ý "LM không chắc"), nên app hiện "1 đề xuất cần xem lại" và người dùng chấp nhận được.
Nay đổi đại từ sang đại từ khác bị chặn vì lý do bảo vệ (không thành gợi ý), còn phép xoá "đã" lặp vẫn giữ.
Ở chế độ mặc định, viết hoa giả tại ranh giới khối do server tự chia ("mọi" -> "Mọi") cũng không còn được gửi.
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from preservation import preserve  # noqa: E402

TEXT = "cuối tuần rồi nhóm mình đi Đà Lạt chơi, trời lạnh quáaa 🥶🥶 !!! Tụi mình đã đã đặt homestay qua Booking lúc 22h30 tối thứ 6, giá 650.000đ một đêm cho 4 người. Sáng thứ 7 cả nhóm đi chợ đêm ăn bánh tráng nướng, ngon xỉuuu luôn :)) Bạn Hùng là kỹ sư IT ở công ty FPT và anh ấy chụp ảnh đẹp lắmmm nha mọi người. Chiều đi hồ Tuyền Lâm thì trời mưa, cả nhóm ướt hết huhu :(( Vì đường trơn nên tụi mình về sớm ??? Tối về mình up ảnh lên https://instagram.com/nhom07 và gửi file qua email dalat.trip@gmail.com cho mọi người. Tổng chi phí là 3.2 triệu, mỗi người góp 800k, hạn chuyển khoản trước ngày 28/12 nhéee. Chuyến đi vui ơi là vuiii, năm sau đi tiếp nhaaa 😍"
KEEP = ["quáaa 🥶🥶 !!!", "Tụi mình đã đặt", "xỉuuu luôn :))", "lắmmm nha mọi người", "huhu :((", "tụi mình về sớm ???",
        "https://instagram.com/nhom07", "dalat.trip@gmail.com", "650.000đ", "22h30", "3.2 triệu", "800k", "28/12 nhéee.",
        "vuiii", "nhaaa 😍", "Booking", "FPT", "Tuyền Lâm", "Đà Lạt"]
WRONG = ["Bọn mình", "đã đã", "quá 🥶", "🥶🥶!!!"]
ERRORS = {"Tụi mình đã đã": "Bọn mình đã", "quáaa 🥶🥶 !!!": "quá 🥶🥶!!!", "xỉuuu": "xỉu", "lắmmm": "lắm",
          "vuiii": "vui", "nhaaa": "nha"}


def fake_correct(t):
    for a, b in ERRORS.items():
        t = t.replace(a, b)
    return t


def apply_all(text, edits):
    out = text
    for e in sorted(edits, key=lambda e: e["start"], reverse=True):
        out = out[:e["start"]] + e["replacement"] + out[e["end"]:]
    return out


# Chế độ mặc định được phép rút gọn từ kéo dài >= 3 chữ về đúng từ gốc (xỉuuu -> xỉu); chế độ bình luận giữ nguyên.
ELONGATED = {"xỉuuu luôn :))": "xỉu luôn :))", "lắmmm nha mọi người": "lắm nha mọi người", "vuiii": "vui",
             "nhaaa 😍": "nha 😍"}


def check(out, mode="comment"):
    keep = KEEP if mode == "comment" else [ELONGATED.get(k, k) for k in KEEP]
    alts = {k: v for k, v in ELONGATED.items()}
    for piece in keep:
        if mode != "comment" and piece in alts.values():
            original = next(k for k, v in alts.items() if v == piece)
            assert piece in out or original in out, (piece, out)
            continue
        assert piece in out, (piece, out)
    for piece in WRONG:
        assert piece not in out, (piece, out)


@pytest.mark.parametrize("mode", ["comment", "default"])
def test_pipeline_keeps_pronoun_and_removes_duplicate(mode):
    res = preserve(TEXT, fake_correct(TEXT), mode=mode)
    check(res["text"], mode)
    assert not any(e.protective for e in res["suggestions"])
    # (mô phỏng "chấp nhận mọi gợi ý" theo offset ký tự được kiểm ở mức API bên dưới)


def test_pronoun_typo_fix_still_allowed():
    assert preserve("Chiều nay tui mình đi học.", "Chiều nay tụi mình đi học.")["text"] == "Chiều nay tụi mình đi học."


@pytest.mark.parametrize("style", ["comment", "default"])
@pytest.mark.parametrize("fake", [True, pytest.param(False, marks=pytest.mark.skipif(
    os.environ.get("RUN_TRANSFORMER") != "1", reason="đặt RUN_TRANSFORMER=1 để chạy ViT5"))])
def test_api_hybrid_no_review_suggestions(monkeypatch, fake, style):
    from fastapi.testclient import TestClient

    import backend.service as service
    from backend.api import app

    if fake:
        class Fake:
            def correct_batch(self, texts):
                return [fake_correct(t) for t in texts]
        monkeypatch.setattr(service, "get_model", lambda name: Fake())
        monkeypatch.setattr(service, "model_revision", lambda name, model: "fake")
    body = {"text": TEXT, "model": "hybrid", "style": style, "normalize_abbrev": True}
    data = TestClient(app).post("/v1/check", json=body).json()
    check(data["output"], style)
    check(apply_all(TEXT, data["edits"]), style)
    assert [e for e in data["edits"] if not e["accepted"]] == []  # không còn "đề xuất cần xem lại"
