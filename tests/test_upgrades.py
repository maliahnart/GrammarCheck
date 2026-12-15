"""Kiểm thử bổ sung cho các nâng cấp: bảo vệ VNU/viết tắt/mã số, 6 luật ngữ pháp, CBOW, Hybrid và Studio UI."""
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from backend import service  # noqa: E402
from backend.api import app  # noqa: E402
from baseline_ml import BigramLM, apply_grammar_rules_detailed, apply_truecase, fix_casing_punct  # noqa: E402
from hybrid_model import HybridCorrector  # noqa: E402
from preservation import preserve  # noqa: E402
from vn_text import is_all_caps_sentence, is_locked_token, is_protected_entity, norm_key, tokenize  # noqa: E402


def test_vnu_acronym_digit_camelcase_protection():
    assert is_protected_entity("VNU")
    assert is_protected_entity("TBA")
    assert is_protected_entity("COVID-19")
    assert is_protected_entity("F0")
    assert is_protected_entity("FastAPI")
    assert is_protected_entity("PyTorch")
    assert not is_protected_entity("Việt")
    assert not is_protected_entity("học")

    # Câu viết hoa toàn bộ không khoá từ thường
    all_caps = tokenize("HÔM NAY TÔI ĐI HỌC")
    assert is_all_caps_sentence(all_caps)
    assert not is_protected_entity("HOC", all_caps_sent=True)

    # Lớp bảo toàn chặn VNU -> NỮ và TBA -> BÀ
    r1 = preserve("Calhoun đã đổi tdên VNU năm 2007.", "Calhoun đã đổi tên NỮ năm 2007.")
    assert "VNU" in r1["text"] and "NỮ" not in r1["text"]
    r2 = preserve("Trạng thái cập nhật là TBA trước ngày 15/12.", "Trạng thái cập nhật là BÀ trước ngày 15/12.")
    assert "TBA" in r2["text"] and "BÀ" not in r2["text"]


def test_six_grammar_rules_and_punct_spacing():
    # 1. Lặp hư từ (nhưng giữ từ láy hợp lệ như 'từ từ', 'ngày ngày')
    t1, k1, r1 = apply_grammar_rules_detailed(tokenize("Tôi đã đã đi học ngày ngày"))
    assert " ".join(x for x, keep in zip(t1, k1) if keep) == "Tôi đã đi học ngày ngày"
    assert "dup_function_word" in r1

    # 2. Quan hệ từ thừa liền kề (cộng thêm chỉnh cặp "vì..nhưng" -> "vì..nên")
    t2, k2, r2 = apply_grammar_rules_detailed(tokenize("Tuy do trời mưa nhưng nên ở nhà"))
    assert " ".join(x for x, keep in zip(t2, k2) if keep) == "Tuy do trời mưa nhưng ở nhà"
    t2b, k2b, r2b = apply_grammar_rules_detailed(tokenize("Vì do trời mưa nhưng nên ở nhà"))
    assert " ".join(x for x, keep in zip(t2b, k2b) if keep) == "Vì trời mưa nên ở nhà"
    assert r2b.count("redundant_conjunction") == 2 and "wrong_conj_pair" in r2b

    # 3. Cặp quan hệ từ lệch (vì..nhưng, tuy..nên, nếu..nhưng, không chỉ..nhưng còn)
    for inp, exp in [
        ("Vì trời mưa nhưng đường trơn", "Vì trời mưa nên đường trơn"),
        ("Tuy trời mưa nên tôi vẫn đi", "Tuy trời mưa nhưng tôi vẫn đi"),
        ("Nếu bạn rảnh nhưng hãy gọi nhé", "Nếu bạn rảnh thì hãy gọi nhé"),
        ("Không chỉ đẹp nhưng còn rất bền", "Không chỉ đẹp mà còn rất bền"),
    ]:
        t3, k3, r3 = apply_grammar_rules_detailed(tokenize(inp))
        assert " ".join(x for x, keep in zip(t3, k3) if keep) == exp
        assert "wrong_conj_pair" in r3

    # 4. Số nhiều / bị động kép thừa
    t4, k4, r4 = apply_grammar_rules_detailed(tokenize("Các những bạn đã được bị phạt"))
    assert " ".join(x for x, keep in zip(t4, k4) if keep) == "Các bạn đã bị phạt"
    assert r4.count("redundant_plural_passive") == 2

    # 5 & 6. Khoảng trắng dấu câu & viết hoa đầu câu & kết câu (giữ emoticon + URL)
    fixed = fix_casing_punct("chiều nay , chúng ta xem https://example.com/a,b nhé :)")
    assert fixed.startswith("Chiều nay, chúng ta")
    assert "https://example.com/a,b" in fixed
    assert ":)" in fixed


def test_independent_datasets_exist_and_zero_leakage():
    ind_p = ROOT / "data/test_independent_real.jsonl"
    hc_p = ROOT / "data/test_hard_clean.jsonl"
    assert ind_p.exists() and hc_p.exists()
    ind_rows = [json.loads(l) for l in ind_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    hc_rows = [json.loads(l) for l in hc_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(ind_rows) == 200
    assert len(hc_rows) == 100
    assert all(r["input"] == r["target"] for r in hc_rows)
    train_keys = {norm_key(json.loads(l)["target"]) for l in (ROOT / "data/train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    assert not ({norm_key(r["target"]) for r in ind_rows} & train_keys)
    assert not ({norm_key(r["target"]) for r in hc_rows} & train_keys)


def test_studio_home_and_compare_endpoint(monkeypatch):
    class Dummy:
        def correct_batch(self, texts):
            return [t.replace("hoc", "học") for t in texts]

    monkeypatch.delenv("GRAMMARCHECK_API_KEY", raising=False)
    monkeypatch.setattr(service, "get_model", lambda name: Dummy())
    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "GrammarCheck" in home.text
        cmp_res = client.post("/v1/compare", json={"text": "Tôi đi hoc."})
        assert cmp_res.status_code == 200
        body = cmp_res.json()
        assert [item["model"] for item in body["results"]] == ["ml", "bilstm", "transformer", "hybrid"]
        assert all(item["output"] == "Tôi đi học." for item in body["results"])


def test_phrase_truecase_preserves_common_words():
    phrase_tc = {
        ("hồ", "chí", "minh"): ("Hồ", "Chí", "Minh"),
        ("hà", "nội"): ("Hà", "Nội"),
        ("đà", "nẵng"): ("Đà", "Nẵng"),
        ("việt", "nam"): ("Việt", "Nam"),
    }
    res1 = apply_truecase(
        tokenize("thành phố hồ chí minh là trung tâm kinh tế của việt nam"),
        {"việt"},
        phrase_tc,
    )
    assert " ".join(res1) == "thành phố Hồ Chí Minh là trung tâm kinh tế của Việt Nam"
    res2 = apply_truecase(tokenize("hà nội và đà nẵng đều đẹp"), set(), phrase_tc)
    assert " ".join(res2) == "Hà Nội và Đà Nẵng đều đẹp"
    # Cụm từ thường không nằm trong phrase_truecase giữ nguyên chữ thường
    res3 = apply_truecase(tokenize("học sinh đi học ở trường"), set(), phrase_tc)
    assert " ".join(res3) == "học sinh đi học ở trường"


def test_hybrid_context_abbrev_and_slash_spacing():
    lm = BigramLM(min_bigram=1).fit([
        "chào mọi người hôm nay đi học không",
        "hôm nay đi uống nước đi",
        "đang nói chuyện với bạn thân",
        "tôi muốn mua sách mới",
        "tôi đi mua sách cũ",
    ])

    class FakeML:
        def __init__(self):
            self.lm = lm
            self.truecase = set()
            self.phrase_truecase = {("hồ", "chí", "minh"): ("Hồ", "Chí", "Minh")}

    class FakeTF:
        n_params = 1

        def correct_batch(self, texts, batch_size=16):
            mapping = {
                "chào mn hôm nay đi học ko": "chào mẹ hôm nay đi học không",
                "uống nc đi": "uống nên đi",
                "đang nc với bạn": "đang nên với bạn",
                "tôi mn mua sách": "tôi muốn mua sách",
                "hạn nộp ngày 15/12 nhé": "hạn nộp ngày 15/12 nhé",
                "thành phố hồ chí minh đẹp": "thành phố hồ chí mình đẹp",
            }
            return [mapping[t] for t in texts]

    hy = HybridCorrector(transformer=FakeTF(), ml_model=FakeML())
    # 1) ViT5 đoán sai mn -> mẹ, lớp ngữ cảnh sửa về 'mọi người'
    out1 = hy.correct("chào mn hôm nay đi học ko", normalize_abbrev=True)
    assert "mọi người" in out1 and "mẹ" not in out1 and "không" in out1
    # Khi tắt chuẩn hoá viết tắt, preserve giữ 'mn' nhưng gợi ý đúng 'mọi người' (không phải 'mẹ')
    pres1 = preserve("chào mn hôm nay đi học ko", out1, normalize_abbrev=False)
    assert "mn" in pres1["text"]
    assert any(s.src == "mn" and s.out == "mọi người" for s in pres1["suggestions"])

    # 2) Viết tắt đa nghĩa 'nc': 'uống nước' vs 'đang nói chuyện'
    assert "nước" in hy.correct("uống nc đi", normalize_abbrev=True)
    assert "nói chuyện" in hy.correct("đang nc với bạn", normalize_abbrev=True)

    # 3) Trường hợp 'mn' thực chất là gõ nhầm từ 'muốn': ViT5 'muốn' thắng 'mọi người' nhờ BigramLM
    out3 = hy.correct("tôi mn mua sách", normalize_abbrev=True)
    assert "muốn" in out3

    # 4) Không chèn khoảng trắng quanh dấu '/'
    assert hy.correct("hạn nộp ngày 15/12 nhé", normalize_abbrev=True) == "Hạn nộp ngày 15/12 nhé"

    # 5) Bảo vệ cụm phrase_truecase khỏi lỗi dấu của ViT5 ('hồ chí minh' bị ViT5 sửa nhầm -> 'hồ chí mình')
    assert hy.correct("thành phố hồ chí minh đẹp", normalize_abbrev=True) == "Thành phố Hồ Chí Minh đẹp."


def test_preserve_auto_applies_vi_nhung_nen():
    res = preserve("vì trời mưa nhưng nên tôi ở nhà", "Vì trời mưa nên tôi ở nhà.")
    assert res["text"] == "Vì trời mưa nên tôi ở nhà."
    assert res["suggestions"] == []
