"""Kiểm thử các sửa đổi theo góp ý người đánh giá:
luật ngữ pháp liên từ, bảo vệ số thập phân/URL/email, chế độ bình luận, bật/tắt bảo vệ token."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import vn_text  # noqa: E402
from preservation import preserve, restore_boundaries  # noqa: E402
from vn_text import is_expressive, is_protected_entity, tokenize  # noqa: E402

ML_PATH = ROOT / "models/ml_baseline.pkl"


# ----------------------------- tách token ---------------------------------
@pytest.mark.parametrize("text, token", [
    ("TLS 1.3 an toàn", "1.3"),
    ("điểm F0.5 cao", "F0.5"),
    ("lúc 12:30 nhé", "12:30"),
    ("ngày 15/12 họp", "15/12"),
    ("giá 3,5 triệu", "3,5"),
    ("xem https://example.com/bao-cao.", "https://example.com/bao-cao"),
    ("gửi về a.b@uni.edu.vn nhé", "a.b@uni.edu.vn"),
])
def test_tokenize_keeps_numbers_urls_emails(text, token):
    assert token in tokenize(text)


def test_tokenize_splits_final_period_from_number():
    assert tokenize("năm 2007.") == ["năm", "2007", "."]


def test_is_expressive():
    assert is_expressive("!!!")
    assert is_expressive("...")
    assert is_expressive("quáaaa")
    assert not is_expressive("quá")
    assert not is_expressive("!")
    assert not is_expressive("1000")


# ----------------------------- chế độ bình luận ---------------------------
def test_restore_boundaries_keeps_source_case_and_end():
    assert restore_boundaries("làm toi tưởng quạt hư cơ", "Làm tôi tưởng quạt hư cơ.") == "làm tôi tưởng quạt hư cơ"
    assert restore_boundaries("quá đã!!!", "Quá đã!") == "quá đã!!!"
    assert restore_boundaries("Hôm nay vui", "hôm nay vui.") == "Hôm nay vui"


def test_preserve_comment_mode():
    r = preserve("làm toi tưởng quạt hư cơ", "Làm tôi tưởng quạt hư cơ.", mode="comment")
    assert r["text"] == "làm tôi tưởng quạt hư cơ"
    r = preserve("Đẹp quáaaa :))", "Đẹp quá :))", mode="comment")
    assert "quáaaa" in r["text"] and ":))" in r["text"]


def test_preserve_default_mode_unchanged_behaviour():
    r = preserve("làm toi tưởng", "Làm tôi tưởng.")
    assert r["text"].startswith("Làm")


def test_preserve_rejects_unknown_mode():
    with pytest.raises(ValueError):
        preserve("a", "a", mode="xyz")


# ----------------------------- bảo vệ token -------------------------------
def test_entity_protection_toggle():
    assert is_protected_entity("VNU")
    vn_text.ENTITY_PROTECTION = False
    try:
        assert not is_protected_entity("VNU")
    finally:
        vn_text.ENTITY_PROTECTION = True


# ----------------------------- luật ngữ pháp (ML) -------------------------
@pytest.fixture(scope="module")
def ml():
    if not ML_PATH.exists():
        pytest.skip("chưa có models/ml_baseline.pkl")
    from baseline_ml import MLCorrector
    return MLCorrector.load(ML_PATH)


@pytest.mark.parametrize("text", [
    "Cảm giác khi tự tin vì thi tốt nhưng lại điểm dưới tb",
    "Dù bận, bạn nên ngủ sớm.",
    "Tuy nhiên, bạn nên đi.",
    "Tôi hỏi nếu rảnh nhưng anh bận.",
    "Giao thức TLS 1.3 và chỉ số F0.5 vẫn giữ nguyên.",
])
def test_ml_keeps_correct_sentences(ml, text):
    out = ml.correct(text)
    for word in ("nhưng", "nên", "nếu"):
        assert out.lower().split().count(word) == text.lower().split().count(word)
    if "1.3" in text:
        assert "1.3" in out and "F0.5" in out
    if "nhưng lại" in text:
        assert "nhưng lại" in out


@pytest.mark.parametrize("text, expect", [
    ("Vì trời mưa nhưng tôi ở nhà.", "nên"),
    ("Mặc dù mệt nên anh ấy vẫn đi làm.", "nhưng"),
    ("Nếu trời mưa nhưng tôi ở nhà.", "thì"),
])
def test_ml_fixes_wrong_connective_pairs(ml, text, expect):
    assert expect in ml.correct(text).split()


# ----------------------------- API ----------------------------------------
def test_api_schema_accepts_style():
    pytest.importorskip("pydantic")
    sys.path.insert(0, str(ROOT))
    from backend.schemas import CheckRequest
    assert CheckRequest(text="abc").style == "default"
    assert CheckRequest(text="abc", style="comment").style == "comment"
    with pytest.raises(Exception):
        CheckRequest(text="abc", style="xyz")
