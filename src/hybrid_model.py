"""Mô hình Hybrid: ViT5 cho lỗi chính tả/dấu + luật ngữ pháp/viết hoa/dấu câu của ML + lớp bảo toàn.

Quy trình cho mỗi câu:
  1. ViT5 (nrl-ai/vn-spell-correction-base) sửa lỗi chính tả, gõ phím, thiếu/sai dấu, nhầm phụ âm.
  2. Khôi phục mọi token được bảo vệ (viết tắt in hoa VNU/TBA/NLP, mã có chữ số COVID-19/F0,
     CamelCase, URL, từ biểu cảm/emoticon) nếu ViT5 làm biến đổi hoặc xoá mất.
  3. Mở rộng viết tắt không đa nghĩa (khi bật tuỳ chọn) và truecasing tên riêng theo corpus.
  4. Áp dụng 6 nhóm quy tắc ngữ pháp tiếng Việt, chuẩn hoá khoảng trắng dấu câu, viết hoa đầu câu
     và bổ sung dấu kết câu cho văn bản trang trọng.
Sau bước này, kết quả thô đi qua cùng lớp bảo toàn văn phong (`preservation.preserve`).
"""
from __future__ import annotations

import difflib
from pathlib import Path

from baseline_ml import INFORMAL_MARKERS, MLCorrector, apply_grammar_rules, apply_truecase, fix_casing_punct
from pretrained_model import TransformerCorrector
from vn_text import (ABBREVIATIONS, AMBIGUOUS_ABBREVIATIONS, abbrev_candidates,
                     is_all_caps_sentence, is_locked_token, is_protected,
                     is_word, match_case, nfc, remove_diacritics, tokenize_with_spans)

ROOT = Path(__file__).resolve().parents[1]
_NO_SPACE_BEFORE = {",", ".", ";", ":", "!", "?", ")", "]", "}", "%"}
_NO_SPACE_AFTER = {"(", "[", "{"}


def _score_context_candidate(lm, left: str, words: list[str], right: str, bonus: float = 0.0) -> float:
    """Chấm điểm ứng viên theo xác suất hai chiều BigramLM (chuẩn hoá độ dài) với từ trước và từ sau."""
    if not words:
        return -1e9
    if lm is None:
        return bonus
    seq = [left.lower()] + [w.lower() for w in words] + [right.lower()]
    total = sum(lm.logp(seq[k], seq[k + 1]) for k in range(len(seq) - 1))
    return total / (len(words) + 1) + bonus


class HybridCorrector:
    """Kết hợp ViT5 (chính tả) + luật ngữ pháp/viết hoa/dấu câu của ML."""

    def __init__(
        self,
        transformer: TransformerCorrector | None = None,
        ml_model: MLCorrector | None = None,
        model_name: str = "nrl-ai/vn-spell-correction-base",
        ml_path: str | Path | None = None,
        device: str | None = None,
        max_length: int = 256,
        num_beams: int = 1,
    ):
        self.transformer = transformer or TransformerCorrector(
            model_name=model_name, device=device, max_length=max_length, num_beams=num_beams
        )
        if ml_model is None:
            path = Path(ml_path) if ml_path else ROOT / "models/ml_baseline.pkl"
            ml_model = MLCorrector.load(path)
            if hasattr(ml_model, "clf") and not hasattr(ml_model.clf, "multi_class"):
                ml_model.clf.multi_class = "auto"
        self.ml = ml_model
        self.truecase: set[str] = getattr(ml_model, "truecase", set())
        self.phrase_truecase: dict[tuple[str, ...], tuple[str, ...]] = getattr(ml_model, "phrase_truecase", {})

    @property
    def n_params(self) -> int:
        return self.transformer.n_params

    def _phrase_protected_indices(self, src_toks: list[str], all_caps: bool) -> set[int]:
        """Đánh dấu chỉ số các token thuộc cụm danh từ riêng trong câu gốc để tránh ViT5 sửa sai dấu (vd 'minh' -> 'mình')."""
        protected: set[int] = set()
        if all_caps or not self.phrase_truecase or not src_toks:
            return protected
        i, n_toks = 0, len(src_toks)
        while i < n_toks:
            matched = False
            for n in (4, 3, 2):
                if i + n <= n_toks:
                    span = src_toks[i : i + n]
                    key = tuple(t.lower() for t in span)
                    if key in self.phrase_truecase and not any(is_locked_token(t, all_caps) for t in span):
                        protected.update(range(i, i + n))
                        i += n
                        matched = True
                        break
            if not matched:
                i += 1
        return protected

    def _align_slots(self, src_toks: list[str], out_toks: list[str], all_caps: bool) -> list[tuple[str | None, list[str]]]:
        """Căn chỉnh token gốc và đầu ra ViT5 thành các slot (src_orig, vit5_toks) để bảo vệ thực thể và khử nhập nhằng."""
        if not src_toks:
            return [(None, out_toks)] if out_toks else []
        phrase_idx = self._phrase_protected_indices(src_toks, all_caps)

        def _is_kept(si: int) -> bool:
            return is_locked_token(src_toks[si], all_caps) or si in phrase_idx

        sk = [remove_diacritics(t.lower()) for t in src_toks]
        ok = [remove_diacritics(t.lower()) for t in out_toks]
        sm = difflib.SequenceMatcher(a=sk, b=ok, autojunk=False)
        slots: list[tuple[str | None, list[str]]] = []
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == "equal" or (op == "replace" and i2 - i1 == j2 - j1):
                for si, oj in zip(range(i1, i2), range(j1, j2)):
                    orig = src_toks[si]
                    toks = [orig] if _is_kept(si) else [out_toks[oj]]
                    slots.append((orig, toks))
            elif op == "replace":
                if any(_is_kept(k) for k in range(i1, i2)):
                    for k in range(i1, i2):
                        slots.append((src_toks[k], [src_toks[k]]))
                elif i2 - i1 == 1:
                    slots.append((src_toks[i1], out_toks[j1:j2]))
                else:
                    # Khối không cân (vd ViT5 gộp/mở rộng nhiều token có chứa viết tắt): giữ nguyên cặp ánh xạ tốt nhất.
                    unambig = [
                        k for k in range(i1, i2)
                        if src_toks[k].lower() in ABBREVIATIONS and src_toks[k].lower() not in AMBIGUOUS_ABBREVIATIONS
                    ]
                    if len(unambig) == (i2 - i1) and (j2 - j1) >= (i2 - i1):
                        # Phân bổ đều cho từng viết tắt nếu số token đủ, ưu tiên lớp ngữ cảnh xử lý ở bước sau.
                        for pos, k in enumerate(range(i1, i2)):
                            seg = out_toks[j1 + pos : j1 + pos + 1] if pos < (j2 - j1) else []
                            slots.append((src_toks[k], seg))
                    else:
                        slots.append((None, out_toks[j1:j2]))
            elif op == "delete":
                for si in range(i1, i2):
                    orig = src_toks[si]
                    low = orig.lower()
                    if _is_kept(si):
                        slots.append((orig, [orig]))
                    elif low in ABBREVIATIONS and low not in AMBIGUOUS_ABBREVIATIONS:
                        slots.append((orig, []))
            elif op == "insert":
                slots.append((None, out_toks[j1:j2]))
        return slots

    def _resolve_locked_and_abbrevs(
        self, src_toks: list[str], out_toks: list[str], all_caps: bool, normalize_abbrev: bool = True
    ) -> list[str]:
        """Khôi phục thực thể bị khoá và chọn lọc phương án mở rộng viết tắt theo ngữ cảnh hai chiều."""
        slots = self._align_slots(src_toks, out_toks, all_caps)
        resolved = [list(v) for _, v in slots]
        lm = getattr(self.ml, "lm", None)

        for idx, (src_orig, vit5_toks) in enumerate(slots):
            if src_orig is None or is_locked_token(src_orig, all_caps):
                continue
            low = src_orig.lower()
            if low not in ABBREVIATIONS or low in AMBIGUOUS_ABBREVIATIONS:
                continue

            left = "<s>"
            for p in range(idx - 1, -1, -1):
                if resolved[p]:
                    left = resolved[p][-1].lower()
                    break
            right = "</s>"
            for n in range(idx + 1, len(resolved)):
                if resolved[n]:
                    right = resolved[n][0].lower()
                    break

            abbrev_pool: list[list[str]] = []
            seen: set[tuple[str, ...]] = set()
            for cand_str in abbrev_candidates(src_orig):
                words = cand_str.split()
                key = tuple(w.lower() for w in words)
                if key not in seen:
                    seen.add(key)
                    abbrev_pool.append(words)

            if not abbrev_pool:
                continue
            best_abbrev_words = max(
                abbrev_pool,
                key=lambda words: _score_context_candidate(lm, left, words, right, bonus=0.0),
            )
            best_abbrev_score = _score_context_candidate(lm, left, best_abbrev_words, right, bonus=0.0)

            use_vit5 = False
            if lm is not None and vit5_toks:
                vkey = tuple(t.lower() for t in vit5_toks)
                if vkey != (low,) and vkey not in seen:
                    v_first, v_last = vkey[0], vkey[-1]
                    has_left = (left == "<s>") or ((left, v_first) in lm.bi)
                    has_right = (right == "</s>") or ((v_last, right) in lm.bi)
                    has_nonboundary = ((left != "<s>" and (left, v_first) in lm.bi)
                                       or (right != "</s>" and (v_last, right) in lm.bi))
                    if has_left and has_right and has_nonboundary:
                        v_score = _score_context_candidate(lm, left, vit5_toks, right, bonus=0.0)
                        if v_score - best_abbrev_score > 0.85:
                            use_vit5 = True

            if use_vit5:
                resolved[idx] = list(vit5_toks)
            elif not normalize_abbrev:
                resolved[idx] = [src_orig]
            else:
                resolved[idx] = match_case(src_orig, " ".join(best_abbrev_words)).split()

        out: list[str] = []
        for toks in resolved:
            out.extend(toks)
        return out

    def _join_tokens(self, toks: list[str]) -> str:
        if not toks:
            return ""
        parts = [toks[0]]
        for prev, cur in zip(toks, toks[1:]):
            if cur in _NO_SPACE_BEFORE or prev in _NO_SPACE_AFTER:
                parts.append(cur)
            elif (cur == "/" and prev and prev[-1].isalnum()) or (prev == "/" and cur and cur[0].isalnum()):
                parts.append(cur)
            else:
                parts.append(" " + cur)
        return "".join(parts)

    def _postprocess_one(self, src_text: str, vit5_text: str, normalize_abbrev: bool = True) -> str:
        src_clean = nfc(src_text).strip()
        out_clean = nfc(vit5_text).strip()
        if not src_clean:
            return out_clean
        src_toks = [t for t, _, _ in tokenize_with_spans(src_clean)]
        out_toks = [t for t, _, _ in tokenize_with_spans(out_clean)]
        all_caps = is_all_caps_sentence(src_toks)

        # 1) Bảo toàn thực thể khoá + chọn lọc mở rộng viết tắt dựa trên ngữ cảnh hai chiều (BigramLM vs ViT5).
        toks = self._resolve_locked_and_abbrevs(src_toks, out_toks, all_caps, normalize_abbrev=normalize_abbrev)

        # 2) Truecasing theo cụm 2-4 âm tiết trước, rồi đến âm tiết đơn phổ biến.
        toks = apply_truecase(toks, self.truecase, self.phrase_truecase, all_caps)

        # 3) Áp dụng 6 nhóm quy tắc ngữ pháp.
        rule_toks, keep = apply_grammar_rules(toks)
        kept = [tok for tok, k in zip(rule_toks, keep) if k]

        # 4) Ghép chuỗi + chuẩn hoá khoảng trắng dấu câu, viết hoa đầu câu và dấu kết câu.
        joined = self._join_tokens(kept)
        src_low = {t.lower() for t in src_toks}
        src_has_end_punct = bool(src_clean) and src_clean[-1] in ".!?"
        src_is_informal = bool(src_low & INFORMAL_MARKERS) or any(
            t.lower() in ABBREVIATIONS for t in src_toks
        ) or any(is_protected(t) for t in src_toks)

        fixed = fix_casing_punct(joined)
        # Nếu câu gốc là chat thân mật không có dấu chấm cuối câu, không ép thêm dấu chấm.
        if not src_has_end_punct and src_is_informal and fixed.endswith(".") and not joined.endswith("."):
            fixed = fixed[:-1]
        return fixed

    def correct_batch(self, texts: list[str], batch_size: int = 16, normalize_abbrev: bool = True) -> list[str]:
        vit5_outs = self.transformer.correct_batch(texts, batch_size=batch_size)
        return [self._postprocess_one(src, out, normalize_abbrev=normalize_abbrev)
                for src, out in zip(texts, vit5_outs)]

    def correct(self, text: str, normalize_abbrev: bool = True) -> str:
        return self.correct_batch([text], normalize_abbrev=normalize_abbrev)[0]
