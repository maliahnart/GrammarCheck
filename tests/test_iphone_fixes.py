"""Hồi quy cho các lỗi phát hiện khi chạy thử Hybrid + chế độ bình luận trên iPhone (16/12/2026)."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preservation import load_vocab, preserve  # noqa: E402
from vn_text import deelongate, is_elongated, is_expressive  # noqa: E402

FULL = ("sáng nay cả nhóm họp ở thư viện lúc 7h45 để chuẩn bị báo cáo môn NLP 😍😍 !!! Bạn Lâm đã viết xong "
        "phần giới thiệu, còn Nam thì đang chạy lại mô hình ViT5 trên GPU RTX 3060 với batch size 16. Vì dữ liệu "
        "lớn nên mô hình chạy rất chậm :(( Kết quả F0.5 đạt 0.82 và WER giảm còn 12.5%, tốt hơn bản v2.1 hôm "
        "trước. Mình đã gửi file cho thầy qua email nlp.team07@gmail.com và link https://github.com/nhom07/grammarcheck "
        "nha. Thầy góp ý là phần thực nghiêm cần thêm bảng so sánh, nhưng nhìn chung bài làm khá ổn. Buổi trưa cả "
        "nhóm đi ăn phở ở quận Ba Đình, Hà Nội, ngon quáaa luôn 😋 Chiều về thì trời mưa to quá, đường ngập hết, "
        "xe máy chết máy giữa đường huhu :)) Tối nay tụi mình sẽ hoàn thiện slide và tập thuyết trình, hy vọng "
        "được điểm caoo nhaaa ??? Mã nộp bài là NLP-07-2026, hạn chót 23h59 ngày 20/12.")
MUST_KEEP = ["quáaa", "caoo", "nhaaa", "😍😍 !!!", "chậm :((", ":))", "7h45", "0.82", "12.5%", "v2.1",
             "nlp.team07@gmail.com", "https://github.com/nhom07/grammarcheck", "NLP-07-2026", "23h59", "20/12",
             "RTX 3060", "F0.5"]


@pytest.mark.parametrize("tok,short", [("quáaa", "quá"), ("đẹppp", "đẹp"), ("nhéee", "nhé"), ("vuiii", "vui"),
                                       ("hayyy", "hay"), ("điiii", "đi"), ("caoo", "cao")])
def test_elongation_is_detected_through_diacritics(tok, short):
    assert is_elongated(tok, load_vocab())
    assert deelongate(tok) == short
    assert tok == "caoo" or is_expressive(tok)


def test_real_words_with_double_letters_are_not_elongated():
    vocab = load_vocab()
    for tok in ["xoong", "boong", "cao", "quá", "nha", "https://example.com/aaa"]:
        assert not is_elongated(tok, vocab), tok


@pytest.mark.parametrize("mode", ["default", "comment"])
def test_elongated_words_never_become_other_words(mode):
    # Đầu ra thật của ViT5/Hybrid trước khi sửa.
    raw = "Ngon quá xa luôn, được điểm cao ở nhà ga??? đẹp quá"
    out = preserve("ngon quáaa luôn, được điểm caoo nhaaa ??? đẹppp quá", raw, mode=mode)["text"]
    assert "quá xa" not in out and "nhà ga" not in out
    if mode == "comment":
        assert "quáaa" in out and "caoo nhaaa ???" in out and "đẹppp" in out
    else:  # mặc định chỉ được rút gọn đúng chính từ đó
        assert ("quáaa" in out or "quá luôn" in out) and ("đẹppp" in out or "đẹp quá" in out)


def test_spacing_around_emoticons_numbers_and_codes_follows_source():
    src = "mô hình chạy rất chậm :(( WER còn 12.5%, bay từ TP.HCM, điểm caoo nhaaa ??? hết"
    raw = "Mô hình chạy rất chậm:(( WER còn 12.5 %, bay từ TP. HCM, điểm caoo nhaaa??? hết"
    for mode in ("default", "comment"):
        out = preserve(src, raw, mode=mode)["text"]
        assert "chậm :((" in out and "12.5%" in out and "TP.HCM" in out and "nhaaa ???" in out, (mode, out)


def test_model_inserted_period_mid_sentence_is_rejected_with_its_capitals():
    out = preserve("mình gặp bác sỹ và anh ấy bảo ko sao", "Mình gặp bác sỹ. Và Anh ấy bảo không sao")["text"]
    assert out == "Mình gặp bác sỹ và anh ấy bảo không sao"
    # dấu chấm cuối câu và tên riêng vẫn được sửa
    assert preserve("tôi học tiếng anh ở hà nội", "Tôi học tiếng Anh ở Hà Nội.")["text"] == "Tôi học tiếng Anh ở Hà Nội."


def test_interjection_after_sentence_keeps_its_case():
    out = preserve("lúc nãy cậu được ăn cơm nen đói bụng rồi. hihi :))",
                   "Lúc nãy cậu được ăn cơm nên đói bụng rồi. Hihi :))")["text"]
    assert out.endswith("rồi. hihi :))")


def test_final_particle_nhe_is_not_turned_into_nhe_light():
    assert "nhẹ" not in preserve("oke nhe mn", "Oke nhẹ mọi người")["text"]
    assert "nhẹ" not in preserve("đi chơi nhe", "Đi chơi nhẹ")["text"]
    assert preserve("đi chơi nhe", "Đi chơi nhé")["text"] == "Đi chơi nhé"
    # "nhe" không ở cuối câu: để LM quyết định như cũ (không áp luật tiểu từ)
    assert preserve("anh ấy nhe răng cười", "Anh ấy nhe răng cười")["text"] == "Anh ấy nhe răng cười"


def test_punctuation_spacing_errors_are_still_fixed():
    assert preserve("Chiều nay , chúng ta họp nhé .", "Chiều nay, chúng ta họp nhé.")["text"] == "Chiều nay, chúng ta họp nhé."
    assert preserve("ba chế độ:tài liệu,học tập", "Ba chế độ: tài liệu, học tập")["text"] == "Ba chế độ: tài liệu, học tập"


@pytest.mark.skipif(os.environ.get("RUN_TRANSFORMER") != "1", reason="đặt RUN_TRANSFORMER=1 để chạy ViT5")
@pytest.mark.parametrize("mode", ["comment", "default"])
def test_full_iphone_sentence_with_hybrid(mode):
    from inference import correct_texts

    out = correct_texts([FULL], model="hybrid", mode=mode, normalize_abbrev=True)[0]["output"]
    for piece in MUST_KEEP:
        assert piece in out, (piece, out)
    # "thực nghiêm" (lỗi từ thật, ViT5 bỏ sót) là hạn chế đã biết, xem docs/RERUN_20261215.md
    assert "quá xa" not in out and "nhà ga" not in out
    if mode == "comment":
        assert out.startswith("sáng nay")
