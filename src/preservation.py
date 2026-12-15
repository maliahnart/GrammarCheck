"""Hạn chế sửa quá mức (overcorrection) và bảo toàn văn phong gốc.

Ý tưởng: căn chỉnh câu gốc và câu do mô hình sinh ra ở cấp token, tách thành từng phép sửa
(edit) nhỏ, rồi xét RIÊNG từng phép sửa bằng các quy tắc kiểm tra. Phép sửa hợp lệ được giữ,
phép sửa đáng ngờ bị hoàn tác và chuyển thành "gợi ý". Vì xét riêng từng phép, câu có nhiều lỗi
vẫn được sửa đầy đủ; chỉ những thay đổi không cần thiết bị loại.

Quy tắc chính:
  1. Không sửa/xoá token biểu cảm: hihi, haha, :)), ^^, emoji, URL...
  2. Khi tắt "chuẩn hoá viết tắt": giữ nguyên ko, mik, dc...
  3. Từ gốc là từ hợp lệ trong từ điển -> chỉ chấp nhận thay đổi gần (dấu, nhầm phụ âm, 1-2 ký tự).
  4. Từ gốc không có trong từ điển (lỗi gõ) -> chấp nhận nếu phương án sửa đủ gần chữ gốc.
  5. Không chấp nhận chèn thêm từ mới hoặc xoá từ, trừ dấu câu và các lỗi ngữ pháp có quy tắc
     (lặp hư từ "của của", quan hệ từ thừa "nhưng nên").
  6. Không tự hạ chữ hoa của câu gốc (tên riêng, viết hoa có chủ ý).
  7. Kiểm tra độ tin cậy: khi một TỪ HỢP LỆ bị đổi thành một từ hợp lệ khác (vd "Mai" -> "Mãi"),
     chỉ chấp nhận nếu bigram LM (học từ corpus sạch) cho điểm ngữ cảnh của từ mới cao hơn từ cũ.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from vn_text import (ABBREVIATIONS, DUPLICABLE_FUNCTION_WORDS, REDUNDANT_AFTER, REDUNDANT_PASSIVE,
                     REDUNDANT_PLURAL, VALID_REDUPLICATIONS, abbrev_candidates, edit_distance,
                     deelongate, is_all_caps_sentence, is_elongated, is_expressive, is_protected,
                     is_protected_entity, is_word, nfc, remove_diacritics, tokenize_with_spans)

ROOT = Path(__file__).resolve().parents[1]
_VOCAB: set[str] | None = None
_LM = None

_INITIAL_GROUPS = [{"s", "x"}, {"ch", "tr"}, {"d", "gi", "r"}, {"l", "n"}]
_FINAL_GROUPS = [{"c", "t"}, {"n", "ng", "nh"}]

EXPLAIN = {
    "casing": "Viết hoa",
    "punctuation": "Dấu câu",
    "abbreviation": "Viết tắt -> dạng đầy đủ",
    "diacritic": "Thiếu hoặc sai dấu",
    "phonetic": "Nhầm phụ âm (s/x, ch/tr, d/gi/r, l/n, c/t, n/ng) / sai từ theo ngữ cảnh",
    "grammar": "Lỗi ngữ pháp (lặp từ, quan hệ từ thừa/sai)",
    "spacing": "Tách/ghép từ",
    "spelling": "Lỗi gõ phím / chính tả",
    "insertion": "Thêm từ",
    "deletion": "Xoá từ",
    "rewrite": "Thay từ khác (viết lại)",
}


def load_vocab(path: Path | None = None) -> set[str]:
    """Từ điển âm tiết hợp lệ (tạo khi train ML baseline: models/vocab.txt)."""
    global _VOCAB
    if _VOCAB is None:
        p = path or ROOT / "models/vocab.txt"
        _VOCAB = {line.split("\t")[0] for line in open(p, encoding="utf-8")} if p.exists() else set()
    return _VOCAB


_TRUECASE: set[str] | None = None


def load_lm():
    """Bigram LM lấy từ ML baseline đã train (models/ml_baseline.pkl). Không có thì trả None."""
    global _LM, _TRUECASE
    if _LM is None:
        p = ROOT / "models/ml_baseline.pkl"
        if p.exists():
            from baseline_ml import MLCorrector
            ml = MLCorrector.load(p)
            _LM, _TRUECASE = ml.lm, set(getattr(ml, "truecase", set()))
        else:
            _LM, _TRUECASE = False, set()
    return _LM or None


_COMPOUNDS: set[tuple[str, str]] | None = None


def load_compounds() -> set[tuple[str, str]]:
    """Từ ghép 2 âm tiết trong từ điển Viet74K (data/Viet74K.txt), dạng (âm tiết 1, âm tiết 2) chữ thường."""
    global _COMPOUNDS
    if _COMPOUNDS is None:
        _COMPOUNDS = set()
        p = ROOT / "data/Viet74K.txt"
        if p.exists():
            for line in p.read_text(encoding="utf8").splitlines():
                parts = nfc(line.strip().lower()).split()
                if len(parts) == 2:
                    _COMPOUNDS.add((parts[0], parts[1]))
    return _COMPOUNDS


def _in_compound(word: str, left: str, right: str) -> bool:
    comp = load_compounds()
    return (left, word) in comp or (word, right) in comp


def load_truecase() -> set[str]:
    """Âm tiết thường viết hoa trong corpus (tên riêng: huế, nẵng...), học cùng ML baseline."""
    load_lm()
    return _TRUECASE or set()


# Phép sửa bị chặn vì lý do BẢO VỆ (biểu cảm, mã, tên riêng, tiểu từ...) là sai chắc chắn: không đưa ra làm
# gợi ý, để giao diện duyệt từng phép sửa không thể vô tình áp dụng chúng. Các lý do còn lại (LM không chắc,
# thay đổi lớn, tắt viết tắt, thêm/xoá từ) vẫn hiện thành gợi ý.
PROTECTIVE_REASONS = (
    "Giữ cách kéo dài chữ", "Từ kéo dài để biểu cảm", "Giữ kiểu chữ của từ biểu cảm", "Giữ nguyên từ biểu cảm",
    "Bảo vệ chữ viết tắt", "Không hạ chữ hoa", "Không chèn dấu kết câu", "Tiểu từ cuối câu",
    "Không viết hoa sau dấu chấm", "Giữ tên riêng", "Giữ đại từ", "Giữ từ ghép hợp lệ",
)


@dataclass
class Edit:
    src: str
    out: str
    kind: str
    accepted: bool
    reason: str = ""
    start: int = 0
    end: int = 0
    replacement: str = ""

    @property
    def protective(self) -> bool:
        """Bị từ chối để bảo vệ văn bản gốc: không phải gợi ý cho người dùng."""
        return not self.accepted and self.reason.startswith(PROTECTIVE_REASONS)

    @property
    def explanation(self) -> str:
        return EXPLAIN.get(self.kind, self.kind)


def _is_punct(tok: str) -> bool:
    return not any(ch.isalnum() for ch in tok) and not is_protected(tok)


def _phonetic_pair(a: str, b: str) -> bool:
    a, b = remove_diacritics(a.lower()), remove_diacritics(b.lower())
    for grp in _INITIAL_GROUPS:
        for x in grp:
            for y in grp:
                if x != y and a.startswith(x) and b.startswith(y) and a[len(x):] == b[len(y):]:
                    return True
    for grp in _FINAL_GROUPS:
        for x in grp:
            for y in grp:
                if x != y and a.endswith(x) and b.endswith(y) and a[: -len(x)] == b[: -len(y)]:
                    return True
    return False


def classify(src: list[str], out: list[str]) -> str:
    s, o = " ".join(src), " ".join(out)
    if not src:
        return "punctuation" if all(_is_punct(t) for t in out) else "insertion"
    if not out:
        return "punctuation" if all(_is_punct(t) for t in src) else "deletion"
    if all(_is_punct(t) for t in src + out):
        return "punctuation"
    if s.lower() == o.lower():
        return "casing"
    if len(src) == 1 and o.lower() in abbrev_candidates(s):
        return "abbreviation"
    if len(src) == len(out) and remove_diacritics(s.lower()) == remove_diacritics(o.lower()):
        return "diacritic"
    if len(src) == 1 and len(out) == 1 and _phonetic_pair(s, o):
        return "phonetic"
    if s.replace(" ", "").lower() == o.replace(" ", "").lower():
        return "spacing"
    if {s.lower(), o.lower()} in ({"nhưng", "nên"}, {"nhưng", "thì"}, {"nhưng", "mà"}):
        return "grammar"
    return "spelling"


def _lm_prefers(lm, left: str, right: str, old: str, new: str, margin: float) -> bool:
    """LM ủng hộ từ mới? Nếu từ mới có bigram quan sát được với ngữ cảnh: chỉ cần điểm tăng.
    Nếu không có bằng chứng bigram (điểm chỉ dựa vào backoff, kém tin cậy): cần tăng > margin."""
    old, new = old.lower(), new.lower()

    def score(w):
        return lm.logp(left, w) + lm.logp(w, right)
    evidence = (left, new) in lm.bi or (new, right) in lm.bi
    return score(new) - score(old) > (0.0 if evidence else margin)


# Tiểu từ cuối câu khẩu ngữ: "nhe" ở cuối câu là "nhé"/"nhe", không phải "nhẹ" (nhẹ nhàng).
FINAL_PARTICLES = {"nhe": {"nhe", "nhé"}, "nha": {"nha", "nhá"}, "ne": {"ne", "nè"}, "hen": {"hen", "hén"}}
_AFTER_PARTICLE = {"", "mn", "mng", "mọi", "m.n", "bạn", "b", "ạ", "a", "nha", "nhé", "nè", "ha", "nhá",
                   "các", "anh", "chị", "em", "e", "cả", "ae", "đó", "đấy", "luôn"}
_STOP = {".", "!", "?", "…", "..."}
# Đại từ / từ xưng hô khẩu ngữ hợp lệ: không thay bằng một từ hợp lệ khác (tụi -> bọn, tui -> tôi).
COLLOQUIAL_PRONOUNS = {"tụi", "bọn", "tui", "tôi", "mình", "tớ", "tao", "mày", "ổng", "bả"}


def _particle_context(next_src: str) -> bool:
    """"nhe" là tiểu từ khi đứng cuối (không có dấu chấm), trước !/?, trước từ xưng hô/khẩu ngữ hoặc biểu cảm.
    Trước dấu chấm/phẩy thì để LM quyết định ("loại nhe." -> "loại nhẹ.")."""
    if next_src in _AFTER_PARTICLE or is_protected(next_src) or is_expressive(next_src):
        return True
    return bool(next_src) and _is_punct(next_src) and next_src[0] in "!?"


def _judge(src: list[str], out: list[str], nbr_src: tuple[str, str], kind: str, vocab: set[str],
           normalize_abbrev: bool, ctx: tuple[str, str] = ("<s>", "</s>"), lm=None,
           lm_margin: float = 0.0, all_caps_sent: bool = False, mode: str = "default") -> tuple[bool, str]:
    """Quyết định chấp nhận một phép sửa. Trả về (chấp nhận?, lý do nếu từ chối)."""
    if mode == "comment" and any(is_expressive(t) or is_elongated(t, vocab) for t in src):
        return False, "Giữ cách kéo dài chữ / lặp dấu biểu cảm"
    if any(is_elongated(t) for t in src):  # mặc định: chỉ lặp >= 3 chữ (lặp 2 chữ thường là lỗi gõ: huu, tyy)
        # Chỉ cho phép rút gọn đúng chính từ đó (caoo -> cao), không cho tách/ghép thành từ khác (quáaa -> quá xa).
        if len(src) == 1 and len(out) == 1 and out[0].lower() == deelongate(src[0]).lower():
            return True, ""
        return False, "Từ kéo dài để biểu cảm - không đổi thành từ khác"
    if kind == "casing" and nbr_src[0] and any(is_protected(t) for t in src):
        return False, "Giữ kiểu chữ của từ biểu cảm (hihi, kkk...)"
    if any(is_protected(t) for t in src) and kind != "casing":
        return False, "Giữ nguyên từ biểu cảm / emoticon"
    if any(is_protected_entity(t, all_caps_sent) for t in src):
        return False, "Bảo vệ chữ viết tắt in hoa / mã có chữ số / tên kỹ thuật"
    if kind == "casing":
        if any(a != b and a[:1].isupper() and not b[:1].isupper() for a, b in zip(src, out)):
            return False, "Không hạ chữ hoa của câu gốc"
        return True, ""
    if kind == "punctuation":
        added = [t for t in out if t in _STOP or set(t) <= {".", "!", "?", "…"}]
        if added and not any(t in _STOP or set(t) <= {".", "!", "?", "…"} for t in src) and nbr_src[1] \
                and any(ch.isalnum() for ch in nbr_src[1]):
            return False, "Không chèn dấu kết câu vào giữa câu"
        return True, ""
    low_src = [t.lower() for t in src]
    if (len(src) == 1 and len(out) == 1 and low_src[0] in COLLOQUIAL_PRONOUNS and out[0].lower() != low_src[0]
            and out[0].lower() in COLLOQUIAL_PRONOUNS  # chỉ chặn đổi đại từ này sang đại từ khác,
            and remove_diacritics(out[0].lower()) != remove_diacritics(low_src[0])):  # không chặn sửa dấu (tui -> tụi)
        return False, "Giữ đại từ / từ xưng hô khẩu ngữ (tụi, tui, tớ...)"
    if any(t in ABBREVIATIONS for t in low_src) and not normalize_abbrev:
        return False, "Đã tắt chuẩn hoá viết tắt"
    if kind == "abbreviation":
        return True, ""
    if len(src) == 1 and low_src[0] in FINAL_PARTICLES and _particle_context(nbr_src[1]) \
            and " ".join(out).lower() not in FINAL_PARTICLES[low_src[0]]:
        return False, "Tiểu từ cuối câu (nhe = nhé), không phải từ nội dung"
    if kind == "deletion":
        prev_src, next_src = nbr_src
        w = low_src[0] if len(src) == 1 else None
        if w and (w in DUPLICABLE_FUNCTION_WORDS and w not in VALID_REDUPLICATIONS and w in (prev_src, next_src)
                  or w in REDUNDANT_AFTER.get(prev_src, ())
                  or next_src in REDUNDANT_AFTER.get(w, ())
                  or w in REDUNDANT_PLURAL.get(prev_src, ())
                  or w in REDUNDANT_PASSIVE.get(next_src, ())
                  or (w == "tuy" and prev_src == "dù")):
            return True, ""
        return False, "Không tự ý xoá từ"
    if kind == "insertion":
        return False, "Không tự ý thêm từ mới"
    real_word = (len(src) == 1 and len(out) == 1 and bool(vocab) and low_src[0] in vocab
                 and out[0].lower() in vocab and is_word(src[0]))
    if real_word and lm is not None and kind != "grammar":
        if not _lm_prefers(lm, ctx[0], ctx[1], src[0], out[0], lm_margin):
            return False, "Từ gốc hợp lệ, ngữ cảnh không ủng hộ phương án sửa - chỉ gợi ý"
    # Chế độ bình luận: giữ từ ghép hợp lệ của người viết (điểm danh -> điểm đánh). Chỉ áp ở chế độ này vì với
    # văn bản trang trọng luật gây hại (ổn định để -> đề do "định đề"), đã kiểm trên các tập đánh giá.
    if (mode == "comment" and len(src) == 1 and len(out) == 1 and kind in ("diacritic", "spelling", "phonetic")
            and low_src[0] in vocab and _in_compound(low_src[0], *nbr_src)
            and not _in_compound(out[0].lower(), ctx[0], ctx[1])):
        return False, "Giữ từ ghép hợp lệ (vd điểm danh) - phương án sửa không tạo thành từ"
    if kind in ("diacritic", "phonetic", "grammar", "spacing"):
        return True, ""
    if (len(src) == 1 and len(out) == 1 and low_src[0] in load_truecase() and low_src[0] in vocab
            and is_word(src[0]) and edit_distance(remove_diacritics(low_src[0]), remove_diacritics(out[0].lower())) >= 2):
        return False, "Giữ tên riêng (vd huế, nẵng) - không thay bằng từ khác"
    # Còn lại: lỗi gõ hoặc thay từ.
    s_join = remove_diacritics("".join(low_src))
    o_join = remove_diacritics("".join(t.lower() for t in out))
    dist = edit_distance(s_join, o_join)
    all_valid = all((t in vocab) or not is_word(t) for t in low_src) if vocab else False
    if len(src) == 1 and len(out) == 1:
        if all_valid:
            ok = dist <= 1 or (dist <= 2 and len(s_join) >= 6)
        else:
            ok = dist <= max(2, len(s_join) // 2)
    else:
        # nhiều token: chỉ chấp nhận khi nguồn có từ sai chính tả và tổng thay đổi nhỏ
        ok = (not all_valid) and dist <= max(2, len(s_join) // 3)
    return (True, "") if ok else (False, "Thay đổi lớn so với từ gốc - chỉ đưa ra gợi ý")


def _align(st: list[str], ot: list[str], all_caps_sent: bool = False) -> list[tuple[int, int, int, int]]:
    """Căn chỉnh token theo khoá không dấu + chữ thường (để "me" khớp "mẹ"), trả về các đơn vị
    (i1, i2, j1, j2). Đoạn thay thế cùng độ dài được tách 1-1; dấu câu ở biên được tách riêng."""
    def key(t):
        return remove_diacritics(t.lower())
    sm = difflib.SequenceMatcher(a=[key(t) for t in st], b=[key(t) for t in ot], autojunk=False)
    units = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal" or (op == "replace" and i2 - i1 == j2 - j1):
            units += [(i1 + k, i1 + k + 1, j1 + k, j1 + k + 1) for k in range(i2 - i1)]
            continue
        tail = []
        if any(is_protected(t) or is_protected_entity(t, all_caps_sent) for t in st[i1:i2]):
            units.append((i1, i2, j1, j2))
            continue
        # Tách dấu câu thêm/bớt ở cuối và đầu đoạn để không gộp vào phép sửa từ.
        while j2 > j1 and i2 - i1 != j2 - j1 and _is_punct(ot[j2 - 1]):
            tail.insert(0, (i2, i2, j2 - 1, j2))
            j2 -= 1
        while i2 > i1 and i2 - i1 != j2 - j1 and _is_punct(st[i2 - 1]):
            tail.insert(0, (i2 - 1, i2, j2, j2))
            i2 -= 1
        if i2 - i1 == j2 - j1:
            units += [(i1 + k, i1 + k + 1, j1 + k, j1 + k + 1) for k in range(i2 - i1)]
        elif i2 > i1 or j2 > j1:
            units += _split_abbrev(st, ot, i1, i2, j1, j2) or [(i1, i2, j1, j2)]
        units += tail
    return units


def _split_abbrev(st, ot, i1, i2, j1, j2):
    """Tách đoạn thay thế không cân ("bh mik" -> "Bây giờ mình") thành từng phép sửa 1 token nguồn
    -> k token đích, dựa vào bảng viết tắt. Trả về None nếu không tách được trọn vẹn."""
    units, j = [], j1
    for i in range(i1, i2):
        matched_len = None
        cands = sorted((c.split() for c in abbrev_candidates(st[i])), key=len, reverse=True)
        for exp in cands:
            if j + len(exp) <= j2 and [t.lower() for t in ot[j:j + len(exp)]] == exp:
                matched_len = len(exp)
                break
        n = matched_len if matched_len is not None else 1
        if j + n > j2:
            return None
        units.append((i, i + 1, j, j + n))
        j += n
    return units if j == j2 else None


MODES = ("default", "comment")
_TERMINAL = re.compile(r"[.!?…]+$")
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)


def restore_boundaries(src_text: str, out_text: str) -> str:
    """Chế độ bình luận: giữ kiểu chữ của chữ cái đầu và cụm dấu kết câu đúng như câu gốc.

    Bình luận mạng xã hội thường viết thường đầu câu, không có dấu chấm cuối, hoặc dùng "!!!", "...".
    Đây là văn phong của người viết, không phải lỗi, nên không để mô hình hay luật hậu xử lý thay đổi."""
    src, out = nfc(src_text).strip(), nfc(out_text).strip()
    if not src or not out:
        return out
    m_src, m_out = _LETTER.search(src), _LETTER.search(out)
    if m_src and m_out:
        first_out = out[m_out.start():].split(maxsplit=1)[0]
        keep_caps = len(first_out) > 1 and first_out.isupper()  # VN, HCV, VNU giữ nguyên
        letter = m_out.group()
        if m_src.group().isupper():
            letter = letter.upper()
        elif not keep_caps:
            letter = letter.lower()
        out = out[:m_out.start()] + letter + out[m_out.end():]
    src_end = _TERMINAL.search(src)
    out = _TERMINAL.sub("", out).rstrip()
    return out + (src_end.group() if src_end else "")


def preserve(src_text: str, out_text: str, normalize_abbrev: bool = True, vocab: set[str] | None = None,
             use_lm: bool = True, lm_margin: float = 0.0, strict: bool = True, mode: str = "default") -> dict:
    """So sánh câu gốc và câu mô hình sửa; giữ các phép sửa hợp lệ, hoàn tác phép sửa đáng ngờ.

    strict=False: tắt mọi quy tắc bảo toàn (giữ nguyên output mô hình), chỉ còn tuỳ chọn viết tắt.

    mode="comment": giữ chữ cái đầu và dấu kết câu như câu gốc, giữ kéo dài chữ / lặp dấu biểu cảm.

    Trả về {"text": câu kết quả, "edits": [Edit...], "suggestions": [Edit bị từ chối]}."""
    if mode not in MODES:
        raise ValueError(f"mode phải là một trong {MODES}")
    if mode == "comment":
        out_text = restore_boundaries(src_text, out_text)
    vocab = load_vocab() if vocab is None else vocab
    lm = load_lm() if use_lm else None
    S = tokenize_with_spans(src_text)
    O = tokenize_with_spans(out_text)
    st, ot = [t for t, _, _ in S], [t for t, _, _ in O]
    all_caps_sent = is_all_caps_sentence(st)
    units = _align(st, ot, all_caps_sent=all_caps_sent)

    pieces: list[tuple[str, str]] = []  # (khoảng trắng trước, token)
    edits: list[Edit] = []

    def emit(side, a, b):
        toks, text = (S, src_text) if side == "src" else (O, out_text)
        for k in range(a, b):
            ws = text[toks[k - 1][2]:toks[k][1]] if k > 0 else " "
            pieces.append((ws, toks[k][0]))

    def src_ws(i):
        return src_text[S[i - 1][2]:S[i][1]] if i > 0 else " "

    def keeps_spacing(i):
        """Khoảng trắng quanh token đặc biệt phải giữ như câu gốc (":((" , "12.5%", "TP.HCM", "!!!")."""
        def special(k):
            if k < 0 or k >= len(st):
                return False
            t = st[k]
            if is_protected(t) or is_expressive(t) or is_protected_entity(t, all_caps_sent) or t == "%" \
                    or any(c.isdigit() for c in t):
                return True
            if not (t in {".", "-", "/", "_", "@", ":"} and 0 < k < len(st) - 1):
                return False
            glued = src_ws(k) == "" and src_ws(k + 1) == ""
            code_like = any(any(c.isdigit() for c in x) or (x.isupper() and x.isalpha()) for x in (st[k - 1], st[k + 1]))
            return glued and code_like  # TP.HCM, F0.5, v2.1, 12:30 (không áp cho "độ:tài")
        # Khoảng trắng sau token đặc biệt chỉ giữ khi token kế là chữ/số, để vẫn sửa được "nhé ." -> "nhé."
        glued_to_number = i > 0 and src_ws(i) == "" and any(c.isdigit() for c in st[i - 1])  # "12.5%", "5%,"
        return special(i) or (special(i - 1) and (not _is_punct(st[i]) or glued_to_number))

    after_rejected_stop = False
    for i1, i2, j1, j2 in units:
        src, out = st[i1:i2], ot[j1:j2]
        if src == out:
            for k in range(i2 - i1):
                if mode == "comment" or keeps_spacing(i1 + k):
                    pieces.append((src_ws(i1 + k), st[i1 + k]))
                else:
                    emit("out", j1 + k, j1 + k + 1)
            after_rejected_stop = False
            continue
        kind = classify(src, out)
        nbr_src = (st[i1 - 1].lower() if i1 > 0 else "", st[i2].lower() if i2 < len(st) else "")
        # Ngữ cảnh trái/phải lấy từ câu đã sửa (các từ lân cận đã được sửa).
        ctx = (ot[j1 - 1].lower() if j1 > 0 else "<s>", ot[j2].lower() if j2 < len(ot) else "</s>")
        if strict and after_rejected_stop and kind == "casing":
            ok, reason = False, "Không viết hoa sau dấu chấm mà mô hình tự chèn giữa câu"
        elif strict:
            ok, reason = _judge(src, out, nbr_src, kind, vocab, normalize_abbrev, ctx, lm, lm_margin,
                                all_caps_sent=all_caps_sent, mode=mode)
        elif not normalize_abbrev and any(t.lower() in ABBREVIATIONS for t in src):
            ok, reason = False, "Đã tắt chuẩn hoá viết tắt"
        else:
            ok, reason = True, ""
        start = S[i1][1] if i1 < len(S) else len(src_text)
        end = S[i2 - 1][2] if i2 > i1 else start
        replacement = out_text[O[j1][1]:O[j2 - 1][2]] if j2 > j1 else ""
        edits.append(Edit(" ".join(src), " ".join(out), kind, ok, reason, start, end, replacement))
        # Sau dấu chấm bị từ chối, từ chối luôn chuỗi viết hoa liền sau ("bác sỹ. Và Anh ấy" -> "bác sỹ và anh ấy").
        after_rejected_stop = (after_rejected_stop and kind == "casing") or (
            (not ok) and kind == "punctuation" and reason.startswith("Không chèn dấu kết câu"))
        emit("out", j1, j2) if ok else emit("src", i1, i2)

    text = re.sub(r"[ \t]{2,}", " ","".join(ws + t for ws, t in pieces)).strip()
    return {"text": text, "edits": edits,
            "suggestions": [e for e in edits if not e.accepted and not e.protective]}


def edits_as_dicts(edits: list[Edit]) -> list[dict]:
    return [dict(asdict(e), explanation=e.explanation) for e in edits]
