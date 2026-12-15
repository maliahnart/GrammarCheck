"""Hồi quy 3 đoạn thử iPhone (16/12/2026): emoji liền nhau / ZWJ, "điểm danh", từ kéo dài, chữ "đã" lặp.

Trên iPhone: "điểm danh" thành "điểm đánh" (ViT5 đổi một từ ghép hợp lệ - nay chặn ở chế độ bình luận nhờ
từ điển Viet74K), "mệt xỉuuu" thành "mệt xỉu" và chữ đầu câu bị viết hoa (app chưa bật chế độ bình luận sau
khi cài lại - nay app mặc định bật). Server giữ nguyên emoji liền nhau kể cả khi mô hình tách chúng ra.
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from preservation import preserve  # noqa: E402

P1, P2, P3 = "tuần này lớp mình làm đồ án môn AI, cả nhóm đã đã chạy mô hình BERT trên Google Colab với GPU T4 😵‍💫 !!! Độ chính xác đạt 91.7% và loss giảm còn 0.034 sau 15 epoch. Bạn Linh là trưởng nhóm và chị ấy viết báo cáo hay lắmmm. Mình nộp code lên https://github.com/nhom07/ai-project, mã lớp INT3405 2, hạn chót 23h59 ngày 30/12 nhaaa :))", "hôm qua mình đặt mua tai nghe trên Shopee, giá 1.250.000đ mà giao hàng nhanh quáaa 😍😍 Shop gửi kèm hoá đơn và mã giảm giá SALE50, xài được tới 31/12 nha mn. Tụi mình còn mua thêm cái ốp lưng iPhone 15 Pro, đẹppp xỉu luôn !!! Vì hàng tốt nên mình đánh giá 5 sao ??? Ai cần link thì nhắn qua email shop.review@gmail.com nhéee :3", "sáng nay trời mưa to nên mình đi hoc muộn, tới lớp thì thầy đã điểm danh xong rồi huhu :(( Trưa ăn cơm ở căn tin, món sườn xào chua ngọt ngon vuiii. Chiều mình phải đi làm thêm ở quán cà phê Highlands tới 21h, mệt xỉuuu 🥲 Tối về còn phải ôn bài kiểm tra môn Xác suất thống kê, cố lên nhaaa !!!"
KEEP = {
    "P1": ["tuần này", "cả nhóm đã chạy", "T4 😵\u200d💫 !!!", "91.7%", "0.034", "lắmmm.", "https://github.com/nhom07/ai-project",
           "INT3405 2", "23h59", "30/12 nhaaa :))"],
    "P2": ["hôm qua", "1.250.000đ", "quáaa 😍😍 Shop", "SALE50", "31/12 nha mọi người", "Tụi mình", "iPhone 15 Pro",
           "đẹppp xỉu luôn !!!", "5 sao ???", "shop.review@gmail.com nhéee :3"],
    "P3": ["sáng nay", "đi học muộn", "điểm danh xong", "huhu :((", "vuiii.", "Highlands", "21h", "mệt xỉuuu 🥲",
           "cố lên nhaaa !!!"],
}
WRONG = ["điểm đánh", "đã đã", "😍 😍", "mệt xỉu 🥲", "😵\u200d💫!!!"]
ERRORS = {"đã đã": "đã", "điểm danh": "điểm đánh", "xỉuuu": "xỉu", "😍😍": "😍 😍", "😵\u200d💫 !!!": "😵\u200d💫!!!",
          "hoc": "học", "lắmmm": "lắm", "nha mn.": "nha mọi người."}
TEXTS = {"P1": P1, "P2": P2, "P3": P3}


def fake_correct(t):
    for a, b in ERRORS.items():
        t = t.replace(a, b)
    return t


def apply_all(text, edits):
    out = text
    for e in sorted(edits, key=lambda e: e["start"], reverse=True):
        out = out[:e["start"]] + e["replacement"] + out[e["end"]:]
    return out


def check(name, out):
    for piece in KEEP[name]:
        assert piece in out, (name, piece, out)
    for piece in WRONG:
        assert piece not in out, (name, piece, out)


@pytest.mark.parametrize("name", ["P1", "P2", "P3"])
def test_pipeline_comment_mode(name):
    res = preserve(TEXTS[name], fake_correct(TEXTS[name]), mode="comment")
    check(name, res["text"])
    assert not res["suggestions"]


def test_compound_rule_only_in_comment_mode():
    src, out = "thầy đã điểm danh xong", "thầy đã điểm đánh xong"
    assert preserve(src, out, mode="comment")["text"] == src
    # Chế độ mặc định giữ hành vi đã đánh giá (luật gây hại trên văn bản trang trọng: ổn định để -> đề).
    assert preserve(src, out)["text"] == out


def test_user_typed_emoji_spacing_is_kept(monkeypatch):
    """Nếu bàn phím iPhone đã chèn khoảng trắng giữa các emoji thì server giữ đúng như người dùng gõ."""
    from fastapi.testclient import TestClient

    import backend.service as service
    from backend.api import app

    src = "giao nhanh quáaa 😍 😍  Shop gửi kèm hoá đơn"

    class Fake:
        def correct_batch(self, texts):
            return [t.replace("😍 😍", "😍😍") for t in texts]
    monkeypatch.setattr(service, "get_model", lambda n: Fake())
    monkeypatch.setattr(service, "model_revision", lambda n, m: "fake")
    data = TestClient(app).post("/v1/check", json={"text": src, "model": "hybrid", "style": "comment"}).json()
    assert data["output"] == src and apply_all(src, data["edits"]) == src


@pytest.mark.parametrize("name", ["P1", "P2", "P3"])
@pytest.mark.parametrize("fake", [True, pytest.param(False, marks=pytest.mark.skipif(
    os.environ.get("RUN_TRANSFORMER") != "1", reason="đặt RUN_TRANSFORMER=1 để chạy ViT5"))])
def test_api_hybrid_comment_like_new_app_defaults(monkeypatch, fake, name):
    from fastapi.testclient import TestClient

    import backend.service as service
    from backend.api import app

    if fake:
        class Fake:
            def correct_batch(self, texts):
                return [fake_correct(t) for t in texts]
        monkeypatch.setattr(service, "get_model", lambda n: Fake())
        monkeypatch.setattr(service, "model_revision", lambda n, m: "fake")
    body = {"text": TEXTS[name], "model": "hybrid", "style": "comment", "normalize_abbrev": True, "preserve_style": True}
    data = TestClient(app).post("/v1/check", json=body).json()
    check(name, data["output"])
    check(name, apply_all(TEXTS[name], data["edits"]))
    assert [e for e in data["edits"] if not e["accepted"]] == []
