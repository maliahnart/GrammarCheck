"""Tiện ích xử lý văn bản tiếng Việt dùng chung cho toàn bộ dự án.

Gồm: chuẩn hoá Unicode, tách token, bỏ dấu, danh sách viết tắt / từ cảm thán,
và các hàm so khớp dùng cho sinh lỗi, mô hình và bộ bảo toàn văn phong.
"""
from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------------------
# Chuẩn hoá & tách token
# ---------------------------------------------------------------------------
# Token "từ": chữ/số (có thể nối bằng - hoặc '), còn lại là cụm ký tự dấu câu / emoticon.
_EMOTICON_TOKEN = r"(?:[:;=][-']?[)(\]\[DPpOo3/\|*v]+|\^_?\^|<3+|-_-|T_T)(?!\w)"
# URL, email và số/mã có dấu phân cách bên trong (1.3, F0.5, 12:30, 15/12, 3,5) là MỘT token,
# để không bị tách rồi ghép lại thành "1. 3" hay "15 / 12". Dấu câu đứng cuối URL không thuộc URL.
_URL_TOKEN = r"(?:https?://|www\.)[^\s]*[^\s.,;:!?)\]}\"'”’]"
_EMAIL_TOKEN = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
_NUMBER_TOKEN = r"\w*\d(?:[.,:/]\d+)+\w*"
_TOKEN_RE = re.compile(
    _EMOTICON_TOKEN + "|" + _URL_TOKEN + "|" + _EMAIL_TOKEN + "|" + _NUMBER_TOKEN
    + r"|\w+(?:['’-]\w+)*|[^\w\s]+",
    re.UNICODE,
)
_WORD_RE = re.compile(r"^\w+(?:['’-]\w+)*$", re.UNICODE)

TONE_MARKS = {"́", "̀", "̉", "̃", "̣"}  # sắc, huyền, hỏi, ngã, nặng
VOWEL_MODS = {"̂", "̆", "̛"}  # mũ (â ê ô), trăng (ă), móc (ơ ư)


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", nfc(text)).strip()


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(nfc(text))


def tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def is_word(tok: str) -> bool:
    return bool(_WORD_RE.match(tok)) and not tok.isdigit()


def eval_form(text: str) -> str:
    """Dạng chuẩn hoá thống nhất dùng khi chấm điểm: NFC + tách dấu câu + 1 khoảng trắng."""
    return " ".join(tokenize(text))


def remove_diacritics(text: str) -> str:
    s = unicodedata.normalize("NFD", text)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


def remove_tone(syl: str) -> str:
    """Chỉ bỏ dấu thanh, giữ dấu mũ/móc/trăng (hồng -> hông, được -> đươc)."""
    s = unicodedata.normalize("NFD", syl)
    return nfc("".join(c for c in s if c not in TONE_MARKS))


def has_diacritic(text: str) -> bool:
    return remove_diacritics(text) != text


def match_case(src: str, new: str) -> str:
    """Áp kiểu viết hoa của src lên new."""
    if not src or not new:
        return new
    if src.isupper() and len(src) > 1:
        return new.upper()
    if src[0].isupper():
        return new[0].upper() + new[1:]
    return new


def norm_key(text: str) -> str:
    """Khoá gần-trùng: chữ thường, bỏ dấu, chỉ giữ chữ số. Dùng để chống rò rỉ train/test."""
    s = remove_diacritics(nfc(text).lower())
    return re.sub(r"[^a-z0-9]+", "", s)


# ---------------------------------------------------------------------------
# Viết tắt phổ biến (teencode) -> dạng chuẩn
# ---------------------------------------------------------------------------
ABBREVIATIONS: dict[str, str] = {
    "e": "em", "a": "anh", "c": "chị", "ko": "không", "k": "không", "hok": "không",
    "kh": "không", "khg": "không", "kg": "không", "hem": "không",
    "mik": "mình", "mk": "mình", "mn": "mọi người", "mng": "mọi người",
    "dc": "được", "đc": "được", "dk": "được", "đk": "được",
    "j": "gì", "gi": "gì", "vs": "với", "ng": "người", "nc": "nước",
    "bh": "bây giờ", "bjo": "bây giờ", "r": "rồi", "cx": "cũng", "cg": "cũng",
    "bít": "biết", "bik": "biết", "bn": "bao nhiêu", "v": "vậy", "z": "vậy",
    "ntn": "như thế nào", "lm": "làm", "trc": "trước", "ns": "nói", "nch": "nói chuyện",
    "nhìu": "nhiều", "wa": "quá", "qá": "quá", "ik": "đi", "thik": "thích", "iu": "yêu",
    "ad": "admin", "sn": "sinh nhật", "tks": "cảm ơn", "thanks": "cảm ơn",
}
# Viết tắt đa nghĩa: chỉ mở rộng khi có ngữ cảnh rõ / không nằm trong tập dùng để sinh lỗi.
AMBIGUOUS_ABBREVIATIONS = {"a", "c", "r", "v", "gi", "ng", "k", "ad", "thanks"}

# Danh sách ứng viên viết tắt hỗ trợ nhiều nghĩa theo ngữ cảnh (chọn lọc bằng LM).
ABBREVIATION_CANDIDATES: dict[str, list[str]] = {k: [v] for k, v in ABBREVIATIONS.items()}
ABBREVIATION_CANDIDATES.update({
    "nc": ["nước", "nói chuyện"],
    "bn": ["bao nhiêu", "bạn"],
    "đk": ["được", "đăng ký"],
    "dk": ["được", "đăng ký"],
    "ng": ["người", "ngủ"],
})


def abbrev_candidates(tok: str) -> list[str]:
    """Trả về các phương án mở rộng viết tắt có thể có cho token."""
    return ABBREVIATION_CANDIDATES.get(tok.lower(), [])

# Ngược lại: dạng chuẩn -> các dạng viết tắt (để sinh lỗi). Chỉ dùng dạng 1 âm tiết.
ABBREV_NOISE: dict[str, list[str]] = {}
for _ab, _full in ABBREVIATIONS.items():
    if " " not in _full and _ab not in {"gi", "ad", "thanks", "tks"}:
        ABBREV_NOISE.setdefault(_full, []).append(_ab)

# ---------------------------------------------------------------------------
# Thành phần văn phong cần bảo toàn
# ---------------------------------------------------------------------------
INTERJECTIONS = {
    "hihi", "haha", "hehe", "huhu", "hix", "hic", "hjhj", "hoho", "ahihi", "kaka", "keke",
    "kkk", "kk", "hiuhiu", "hmm", "hm", "uhm", "ừm", "ừ", "ờ", "ơ", "ôi", "ui", "trời",
    "wow", "oke", "ok", "okela", "okie", "yeah", "hả", "hở", "ha", "nha", "nhé", "nhỉ",
    "nè", "á", "ạ", "à", "ơi", "nhá", "hen", "nghen", "đó", "đấy", "thôi", "luôn",
}
EMOTICON_RE = re.compile(
    r"^(?:[:;=xX8][-']?[)(\]\[DPpOo3/\\|*]+|[)(]+:|\^\^|\^_\^|<3+|=+\)+|:+\)+|:v|-_-|T_T)$"
)
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿\U0001F000-\U0001F2FF]")
URL_RE = re.compile(r"^(?:https?://|www\.)\S+$|^\S+@\S+\.\S+$")
# Kéo dài chữ hoặc lặp dấu để nhấn cảm xúc: "quáaaa", "điii", "!!!", "?!", "...".
ELONGATED_RE = re.compile(r"([^\W\d_])\1{2,}", re.UNICODE)
REPEATED_PUNCT_RE = re.compile(r"^(?:[!?]{2,}|[!?]*\.{3,}[!?]*|…+[!?]*)$")


def is_interjection(tok: str) -> bool:
    low = tok.lower()
    if low in INTERJECTIONS:
        return True
    # haha, hahaha, hihihi, kkkk ...
    return bool(re.fullmatch(r"(?:ha|hi|he|hu|ho|hj|hì|há|hí|hê){2,}|k{2,}", low))


def is_emoticon(tok: str) -> bool:
    return bool(EMOTICON_RE.match(tok)) or bool(EMOJI_RE.search(tok))


def _base_chars(tok: str) -> list[tuple[str, str]]:
    """Cặp (ký tự NFC, chữ gốc không dấu, chữ thường) cho từng ký tự: "quáaa" -> á có gốc a."""
    return [(c, remove_diacritics(c).lower()) for c in nfc(tok)]


def is_expressive(tok: str) -> bool:
    """Dấu hiệu cảm xúc có chủ ý: kéo dài chữ ("quáaa", "nhéee", "đẹppp"), lặp dấu ("!!!", "?!", "...").

    So sánh trên chữ gốc đã bỏ dấu, nên nguyên âm mang dấu thanh lặp lại bằng nguyên âm trơn
    ("á" + "aa") cũng được nhận ra."""
    if REPEATED_PUNCT_RE.match(tok):
        return True
    return any(c.isalpha() for c in tok) and bool(ELONGATED_RE.search(remove_diacritics(nfc(tok)).lower()))


def deelongate(tok: str) -> str:
    """Bỏ phần kéo dài chữ, giữ ký tự đầu của mỗi chuỗi lặp (kèm dấu): quáaa -> quá, đẹppp -> đẹp, caoo -> cao."""
    out: list[str] = []
    prev = None
    for c, base in _base_chars(tok):
        if base.isalpha() and base == prev:
            continue
        out.append(c)
        prev = base
    return "".join(out)


def is_elongated(tok: str, vocab: set[str] | None = None) -> bool:
    """Từ bị kéo dài để biểu cảm. Lặp >= 3 chữ luôn tính. Lặp 2 chữ ("caoo", "nhaa") chỉ tính khi có
    vocab (chế độ bình luận), chữ lặp là nguyên âm ở CUỐI từ, từ gốc không có trong từ điển còn dạng rút
    gọn thì có. Nhờ vậy lỗi gõ "ccá", "tyy" hay từ hợp lệ "xoong" không bị coi là kéo dài."""
    if not any(c.isalpha() for c in tok) or URL_RE.match(tok) or "@" in tok:
        return False
    base = remove_diacritics(nfc(tok)).lower()
    if ELONGATED_RE.search(base):
        return True
    if not vocab or len(base) < 3 or base[-1] != base[-2] or base[-1] not in "aeiouy":
        return False
    low, short = tok.lower(), deelongate(tok).lower()
    return short != low and low not in vocab and short in vocab


def is_protected(tok: str) -> bool:
    """Token mang văn phong/biểu cảm, không được tự ý sửa hoặc xoá."""
    return is_interjection(tok) or is_emoticon(tok) or bool(URL_RE.match(tok))


def is_all_caps_sentence(tokens: list[str]) -> bool:
    """True nếu phần lớn câu viết hoa toàn bộ (tránh coi cả câu hét là viết tắt)."""
    words = [t for t in tokens if is_word(t) and any(c.isalpha() for c in t)]
    if len(words) < 3:
        return False
    return sum(1 for w in words if w.isupper()) / len(words) > 0.70


# Công tắc cho thí nghiệm bóc tách (scripts/ablation_entity_protection.py): cùng checkpoint, chỉ bật/tắt
# cơ chế khoá viết tắt in hoa / mã có chữ số / CamelCase. Mặc định luôn bật.
ENTITY_PROTECTION = True


def is_protected_entity(tok: str, all_caps_sent: bool = False) -> bool:
    """Bảo vệ từ viết tắt in hoa (VNU, TBA, NLP), mã có chữ số (COVID-19, F0, K63) và tên CamelCase."""
    if not ENTITY_PROTECTION:
        return False
    if not tok or not any(ch.isalnum() for ch in tok):
        return False
    if any(ch.isdigit() for ch in tok):
        return True
    if any(ch.islower() for ch in tok) and any(ch.isupper() for ch in tok[1:]):
        return True
    if not all_caps_sent and len(tok) >= 2 and tok.isupper() and any(ch.isalpha() for ch in tok):
        return True
    return False


def is_locked_token(tok: str, all_caps_sent: bool = False) -> bool:
    """Token bị khoá hoàn toàn khỏi sửa chính tả (biểu cảm, URL, viết tắt in hoa, mã số, CamelCase)."""
    return is_protected(tok) or is_protected_entity(tok, all_caps_sent)


# ---------------------------------------------------------------------------
# Quy tắc ngữ pháp đơn giản (dùng chung cho sinh lỗi, ML baseline và bộ bảo toàn)
# ---------------------------------------------------------------------------
# Hư từ hay bị lặp do gõ nhầm: "của của" -> "của". Không gồm từ láy hợp lệ (ngày ngày, từ từ).
DUPLICABLE_FUNCTION_WORDS = {
    "của", "là", "và", "các", "những", "được", "có", "đã", "sẽ", "đang", "trong", "với",
    "cho", "để", "thì", "mà", "nên", "nhưng", "một", "này", "khi", "về", "từ", "tại",
}
# Từ láy hợp lệ dù trùng với hư từ ở trên ("từ từ", "ngày ngày"...) -> quy tắc sửa không được xoá.
VALID_REDUPLICATIONS = {"từ", "ngày", "đời", "người", "nhà"}
# Quan hệ từ thừa đứng ngay sau một quan hệ từ khác: "nhưng nên" -> "nhưng".
REDUNDANT_AFTER = {
    "nhưng": {"nên"},
    "nên": {"nhưng"},
    "vì": {"do"},
    "do": {"vì"},
    "tuy": {"dù"},
    "dù": {"tuy"},
    "bởi": {"do"},
}
# Cặp số nhiều / bị động thừa liền kề: "các những" -> "các", "được bị" -> "bị".
REDUNDANT_PLURAL = {"các": {"những"}, "những": {"các"}}
REDUNDANT_PASSIVE = {"được": {"bị"}, "bị": {"được"}}


def edit_distance(a, b) -> int:
    from rapidfuzz.distance import Levenshtein
    return Levenshtein.distance(a, b)
