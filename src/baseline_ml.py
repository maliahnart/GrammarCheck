"""Mô hình 1 - ML Baseline.

Pipeline 3 bước:
  1. Phát hiện lỗi cấp token: TF-IDF n-gram ký tự + đặc trưng từ điển/ngữ cảnh -> Logistic Regression.
  2. Sinh ứng viên cho token bị nghi lỗi: từ điển âm tiết + biến thể dấu + edit distance 1
     + nhầm lẫn s/x, ch/tr, d/gi/r... + bảng viết tắt.
  3. Chọn ứng viên theo ngữ cảnh: bigram LM (absolute discounting) + chi phí kênh, beam search.
Cộng thêm các quy tắc: lặp hư từ, quan hệ từ thừa, viết hoa đầu câu, dấu câu cuối câu.
"""
from __future__ import annotations

import difflib
import math
import pickle
import re
from collections import Counter, defaultdict

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from vn_text import (ABBREVIATIONS, DUPLICABLE_FUNCTION_WORDS, REDUNDANT_AFTER, REDUNDANT_PASSIVE,
                     REDUNDANT_PLURAL, URL_RE, VALID_REDUPLICATIONS, abbrev_candidates,
                     has_diacritic, is_all_caps_sentence, is_locked_token, is_protected, is_word,
                     match_case, remove_diacritics, tokenize, tokenize_with_spans)

LETTERS = "abcdefghijklmnopqrstuvwxyz"
INITIAL_SWAPS = [("tr", "ch"), ("ch", "tr"), ("gi", "d"), ("d", "gi"), ("r", "d"), ("d", "r"), ("r", "gi"),
                 ("gi", "r"), ("s", "x"), ("x", "s"), ("l", "n"), ("n", "l")]
FINAL_SWAPS = [("ng", "n"), ("n", "ng"), ("c", "t"), ("t", "c"), ("nh", "n"), ("n", "nh")]
QUESTION_END = {"không", "chưa", "nhỉ", "hả", "chứ", "sao", "gì", "nào", "đâu", "à"}
INFORMAL_MARKERS = {"em", "mình", "tớ", "cậu", "mày", "tao", "bạn", "ơi", "nha", "nhé", "nhỉ", "ạ", "á", "hả",
                    "luôn", "quá", "ghê", "lắm"}


# ---------------------------------------------------------------------------
class BigramLM:
    """Bigram LM với absolute discounting, nội suy với unigram (add-one)."""

    def __init__(self, d: float = 0.75, min_bigram: int = 2):
        self.d, self.min_bigram = d, min_bigram

    def fit(self, sentences):
        uni, bi = Counter(), Counter()
        for s in sentences:
            toks = ["<s>"] + [t.lower() for t in tokenize(s)] + ["</s>"]
            uni.update(toks)
            bi.update(zip(toks[:-1], toks[1:]))
        self.uni = dict(uni)
        self.total = sum(uni.values())
        self.V = len(uni) + 1
        self.bi = {k: v for k, v in bi.items() if v >= self.min_bigram}
        followers = Counter(k[0] for k in self.bi)
        self.n1plus = dict(followers)
        return self

    def p_uni(self, w):
        return (self.uni.get(w, 0) + 1) / (self.total + self.V)

    def logp(self, prev, w):
        cp = self.uni.get(prev, 0)
        pu = self.p_uni(w)
        if cp == 0:
            return math.log(pu)
        c = self.bi.get((prev, w), 0)
        lam = self.d * self.n1plus.get(prev, 0) / cp
        return math.log(max(c - self.d, 0) / cp + max(lam, 1e-3) * pu)


# ---------------------------------------------------------------------------
class MLCorrector:
    def __init__(self, top_k: int = 25, beam: int = 8, feature_mode: str = "tfidf_bigram", cbow=None):
        self.top_k, self.beam = top_k, beam
        self.threshold = 0.5
        self.w_channel = 1.5
        self.feature_mode = feature_mode
        self.cbow = cbow

    # ------------------------ từ điển & ứng viên -------------------------
    def build_lexicon(self, lm_sentences, min_count: int = 2):
        self.lm = BigramLM().fit(lm_sentences)
        self.vocab = {w: c for w, c in self.lm.uni.items() if c >= min_count and is_word(w)}
        idx = defaultdict(list)
        for w, c in self.vocab.items():
            idx[remove_diacritics(w)].append((w, c))
        self.index = {k: [w for w, _ in sorted(v, key=lambda x: -x[1])] for k, v in idx.items()}
        # Truecasing: từ và cụm 2-4 âm tiết hầu như luôn viết hoa khi đứng giữa câu (Việt Nam, Hồ Chí Minh...).
        cap, tot = Counter(), Counter()
        phrase_cap, phrase_tot = Counter(), Counter()
        for s in lm_sentences:
            s_toks = tokenize(s)
            if is_all_caps_sentence(s_toks):
                continue
            for t in s_toks[1:]:
                if is_word(t):
                    tot[t.lower()] += 1
                    cap[t.lower()] += t[0].isupper()
            for n in (2, 3, 4):
                for i in range(1, len(s_toks) - n + 1):
                    span = s_toks[i : i + n]
                    if all(is_word(t) and len(t) > 1 for t in span):
                        key = tuple(t.lower() for t in span)
                        phrase_tot[key] += 1
                        if all(t[0].isupper() and not t.isupper() for t in span):
                            phrase_cap[key] += 1
        self.truecase = {w for w, n in tot.items() if n >= 20 and cap[w] / n >= 0.95}
        self.phrase_truecase: dict[tuple[str, ...], tuple[str, ...]] = {
            k: tuple(t[0].upper() + t[1:] for t in k)
            for k, n in phrase_tot.items()
            if n >= 15 and phrase_cap[k] / n >= 0.92
        }

    def in_dict(self, w: str) -> bool:
        return w.lower() in self.vocab

    def candidates(self, tok: str) -> list[tuple[list[str], float]]:
        """Trả về [(chuỗi token thay thế, chi phí kênh)], đã sắp theo chi phí rồi tần suất."""
        t = tok.lower()
        if not is_word(t):
            return []
        cands: dict[tuple, float] = {}

        def add(words, cost):
            key = tuple(words)
            if key != (t,) and (key not in cands or cost < cands[key]):
                cands[key] = cost

        for idx_c, cand in enumerate(abbrev_candidates(t)):
            add(cand.split(), 0.2 if idx_c == 0 else 0.25)
        base = remove_diacritics(t)
        no_diac = not has_diacritic(t)
        for w in self.index.get(base, [])[: self.top_k]:
            add([w], 0.5 if no_diac else 1.0)
        # Edit distance 1 trên dạng không dấu.
        short_penalty = 1.5 if len(base) <= 2 else 0.0  # token rất ngắn: sửa 1 ký tự rất dễ sai
        for e in _edits1(base):
            for w in self.index.get(e, [])[:5]:
                add([w], 2.5 + short_penalty + (0 if no_diac or remove_diacritics(w) == w else 0.3))
        # Nhầm lẫn phụ âm đầu / cuối.
        for a, b in INITIAL_SWAPS:
            if t.startswith(a) and not t.startswith("đ"):
                for w in self.index.get(remove_diacritics(b + t[len(a):]), [])[:8]:
                    add([w], 1.8)
        for a, b in FINAL_SWAPS:
            if t.endswith(a):
                for w in self.index.get(remove_diacritics(t[: -len(a)] + b), [])[:8]:
                    add([w], 1.8)
        ranked = sorted(cands.items(), key=lambda kv: (kv[1], -self.vocab.get(kv[0][0], 0)))
        return [(list(k), v) for k, v in ranked[: self.top_k]]

    # ------------------------ đặc trưng phát hiện ------------------------
    def _numeric_features(self, toks_low: list[str], i: int, locked: bool = False) -> list[float]:
        t = toks_low[i]
        mode = getattr(self, "feature_mode", "tfidf_bigram")
        cbow = getattr(self, "cbow", None)
        prev = toks_low[i - 1] if i > 0 else "<s>"
        nxt = toks_low[i + 1] if i + 1 < len(toks_low) else "</s>"
        freq = self.vocab.get(t, 0)
        is_locked = float(locked or is_protected(t))

        if mode == "tfidf_only":
            # Chỉ dựa vào bản thân token (không dùng xác suất từ xung quanh).
            return [float(self.in_dict(t)), math.log1p(freq) / 10, float(t in ABBREVIATIONS),
                    float(has_diacritic(t)), min(len(t), 10) / 10, is_locked]

        if mode == "cbow_only":
            assert cbow is not None
            cands = [words[0] for words, _ in self.candidates(t)[:12]]
            c_score = cbow.surrounding_context_score(toks_low, i, t)
            c_gain = cbow.best_candidate_cbow_gain(toks_low, i, cands)
            c_cov = float(cbow.context_vector(toks_low, i) is not None)
            c_in = float(t in cbow.word2id)
            return [c_score / 6.0, max(min(c_gain, 6.0), -6.0) / 6.0, c_cov, c_in, is_locked]

        s_t = self.lm.logp(prev, t) + self.lm.logp(t, nxt)
        best_gain = -10.0
        n_c = 0
        cand_list = self.candidates(t)[:12]
        for words, cost in cand_list:
            n_c += 1
            s = self.lm.logp(prev, words[0]) + self.lm.logp(words[-1], nxt) - cost
            best_gain = max(best_gain, s - s_t)
        base_feats = [float(self.in_dict(t)), math.log1p(freq) / 10, float(t in ABBREVIATIONS),
                      float(has_diacritic(t)), min(len(t), 10) / 10, max(min(best_gain, 15), -10) / 10,
                      s_t / 20, n_c / 12, is_locked]
        if mode == "tfidf_bigram_cbow" and cbow is not None:
            cands = [words[0] for words, _ in cand_list]
            c_score = cbow.surrounding_context_score(toks_low, i, t)
            c_gain = cbow.best_candidate_cbow_gain(toks_low, i, cands)
            c_cov = float(cbow.context_vector(toks_low, i) is not None)
            base_feats.extend([c_score / 6.0, max(min(c_gain, 6.0), -6.0) / 6.0, c_cov])
        return base_feats

    def _token_examples(self, text: str):
        toks = tokenize(text)
        low = [t.lower() for t in toks]
        all_caps = is_all_caps_sentence(toks)
        idxs = [i for i, t in enumerate(toks) if is_word(t)]
        locked_flags = [is_locked_token(t, all_caps) for t in toks]
        return toks, low, idxs, locked_flags

    def featurize(self, items):
        """items: list[(toks_low, i)] hoặc (toks_low, i, locked) -> ma trận đặc trưng."""
        num = np.array([self._numeric_features(it[0], it[1], it[2] if len(it) > 2 else False) for it in items],
                       dtype=np.float32)
        if getattr(self, "feature_mode", "tfidf_bigram") == "cbow_only":
            return csr_matrix(num * 3.0)
        strs = [f"<{it[0][it[1]]}>" for it in items]
        return hstack([self.tfidf.transform(strs), csr_matrix(num * 3.0)]).tocsr()

    # ------------------------------ huấn luyện ---------------------------
    def fit_detector(self, pairs, max_tokens: int = 400_000, rng=None):
        items, labels = [], []
        for inp, tgt in pairs:
            toks, low, idxs, locked_flags = self._token_examples(inp)
            lab = token_labels(low, [t.lower() for t in tokenize(tgt)])
            for i in idxs:
                items.append((low, i, locked_flags[i]))
                labels.append(0 if locked_flags[i] else lab[i])
            if len(items) >= max_tokens:
                break
        if getattr(self, "feature_mode", "tfidf_bigram") != "cbow_only":
            self.tfidf = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=3, sublinear_tf=True)
            self.tfidf.fit([f"<{it[0][it[1]]}>" for it in items])
        else:
            self.tfidf = None
        X = self.featurize(items)
        y = np.array(labels)
        self.clf = LogisticRegression(max_iter=2000, C=2.0, class_weight={0: 1.0, 1: 2.0})
        self.clf.fit(X, y)
        return {"n_tokens": len(y), "pos_rate": float(y.mean()), "feature_mode": getattr(self, "feature_mode", "tfidf_bigram")}

    # ------------------------------ suy luận -----------------------------
    def detect(self, text: str) -> list[tuple[str, float]]:
        toks, low, idxs, locked_flags = self._token_examples(text)
        probs = [0.0] * len(toks)
        if idxs:
            p = self.clf.predict_proba(self.featurize([(low, i, locked_flags[i]) for i in idxs]))[:, 1]
            for i, pi in zip(idxs, p):
                probs[i] = 0.0 if locked_flags[i] else float(pi)
        return list(zip(toks, probs))

    def correct(self, text: str) -> str:
        spans = tokenize_with_spans(text)
        if not spans:
            return text
        toks = [t for t, _, _ in spans]
        low = [t.lower() for t in toks]
        all_caps = is_all_caps_sentence(toks)
        probs = [p for _, p in self.detect(text)]
        options = []
        for i, t in enumerate(low):
            opts = [([t], 0.0)]
            if probs[i] >= self.threshold and not is_locked_token(toks[i], all_caps):
                opts += self.candidates(t)
            options.append(opts)
        best = self._beam(options)
        # Ghép lại văn bản, giữ nguyên khoảng trắng gốc và kiểu viết hoa.
        new_toks = []
        for (orig, _, _), words in zip(spans, best):
            if is_locked_token(orig, all_caps):
                new_toks.append(orig)
            else:
                new_toks.append(" ".join(words) if words == [orig.lower()] else match_case(orig, " ".join(words)))
        new_toks = [orig if nt.lower() == orig.lower() else nt for (orig, _, _), nt in zip(spans, new_toks)]
        # Truecasing theo cụm 2-4 âm tiết trước, rồi đến âm tiết đơn phổ biến.
        new_toks = apply_truecase(
            new_toks, self.truecase, getattr(self, "phrase_truecase", {}), all_caps
        )
        out_toks, keep = apply_grammar_rules([t for t in new_toks])
        pieces = []
        for k, ((_, s, e), nt) in enumerate(zip(spans, out_toks)):
            if not keep[k]:
                continue
            ws = text[spans[k - 1][2]:s] if k > 0 else ""
            pieces.append((ws if pieces else "") + nt)
        return fix_casing_punct("".join(pieces))

    def correct_batch(self, texts: list[str], batch_size: int = 0) -> list[str]:
        return [self.correct(t) for t in texts]

    def _beam(self, options):
        beams = [(0.0, "<s>", [])]
        for opts in options:
            new = []
            for score, last, seq in beams:
                for words, cost in opts:
                    s = score - self.w_channel * cost
                    prev = last
                    for w in words:
                        s += self.lm.logp(prev, w)
                        prev = w
                    new.append((s, prev, seq + [words]))
            new.sort(key=lambda x: -x[0])
            beams = new[: self.beam]
        beams = [(s + self.lm.logp(last, "</s>"), last, seq) for s, last, seq in beams]
        return max(beams, key=lambda x: x[0])[2]

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path) -> "MLCorrector":
        with open(path, "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------------------
def _edits1(w: str) -> set[str]:
    splits = [(w[:i], w[i:]) for i in range(len(w) + 1)]
    deletes = [a + b[1:] for a, b in splits if b]
    transposes = [a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1]
    replaces = [a + c + b[1:] for a, b in splits if b for c in LETTERS]
    inserts = [a + c + b for a, b in splits for c in LETTERS]
    return set(deletes + transposes + replaces + inserts)


def token_labels(src_low: list[str], tgt_low: list[str]) -> list[int]:
    """Nhãn lỗi cho từng token nguồn (1 = token này cần sửa/xoá) dựa trên căn chỉnh với đích."""
    lab = [0] * len(src_low)
    sm = difflib.SequenceMatcher(a=src_low, b=tgt_low, autojunk=False)
    for op, i1, i2, _, _ in sm.get_opcodes():
        if op in ("replace", "delete"):
            for i in range(i1, i2):
                lab[i] = 1
    return lab


# Sau "nhưng" là các từ này thì vế sau là đối lập thật, không phải lỗi cặp "vì ... nhưng".
CONTRAST_MARKERS = {"lại", "vẫn", "cũng", "chưa", "còn", "chẳng", "chả"}
# "tuy nhiên", "dù sao", "dù vậy"... là liên từ chuyển ý, không mở cặp nhượng bộ "tuy ... nhưng".
CONCESSIVE_IDIOMS = {"nhiên", "sao", "vậy", "thế", "gì", "rằng"}
SUBJECT_PRONOUNS = {"tôi", "tao", "tớ", "mình", "ta", "bạn", "cậu", "em", "anh", "chị", "ông", "bà", "họ",
                    "nó", "người", "mọi", "chúng", "các", "mày", "con", "cháu"}


def _clause_initial(act_low: list[str], pos: int, allow_prefix: tuple[str, ...] = ()) -> bool:
    """Từ ở vị trí pos mở đầu một mệnh đề: đầu câu, sau dấu câu, hoặc sau tiền tố ("bởi vì", "mặc dù")."""
    if pos > 0 and act_low[pos - 1] in allow_prefix:
        pos -= 1
    return pos == 0 or not is_word(act_low[pos - 1])


def apply_grammar_rules_detailed(toks: list[str]) -> tuple[list[str], list[bool], list[str]]:
    """6 nhóm quy tắc ngữ pháp tiếng Việt có quy luật rõ ràng.

    Trả về (token sau sửa, cờ giữ token, danh sách tên luật đã áp dụng).
    """
    toks = list(toks)
    keep = [True] * len(toks)
    low = [t.lower() for t in toks]
    applied: list[str] = []

    for i in range(1, len(toks)):
        kept_idx = [j for j in range(i) if keep[j]]
        if not kept_idx:
            continue
        prev = kept_idx[-1]
        prev2 = kept_idx[-2] if len(kept_idx) >= 2 else None
        # 1. Lặp hư từ: "đã đã" -> "đã", "của của" -> "của" (bỏ qua từ láy hợp lệ).
        if low[i] == low[prev] and low[i] in DUPLICABLE_FUNCTION_WORDS and low[i] not in VALID_REDUPLICATIONS:
            keep[i] = False
            applied.append("dup_function_word")
        # 2. Quan hệ từ thừa liền kề: "nhưng nên", "vì do", "tuy dù", "mặc dù tuy".
        elif low[i] in REDUNDANT_AFTER.get(low[prev], ()):
            keep[i] = False
            applied.append("redundant_conjunction")
        elif prev2 is not None and low[prev2] == "mặc" and low[prev] == "dù" and low[i] == "tuy":
            keep[i] = False
            applied.append("redundant_conjunction")
        # 4a. Số nhiều trùng: "các những" -> "các", "những các" -> "những".
        elif low[i] in REDUNDANT_PLURAL.get(low[prev], ()):
            keep[i] = False
            applied.append("redundant_plural_passive")
        # 4b. Bị động kép thừa: "được bị" -> "bị", "bị được" -> "được".
        elif low[i] in REDUNDANT_PASSIVE.get(low[prev], ()):
            keep[prev] = False
            applied.append("redundant_plural_passive")

    # 3. Cặp quan hệ từ lệch: đọc trên các token còn giữ.
    active = [j for j, k in enumerate(keep) if k]
    act_low = [low[j] for j in active]

    def _replace_active(pos_act: int, target: str):
        idx = active[pos_act]
        toks[idx] = match_case(toks[idx], target)
        low[idx] = target
        act_low[pos_act] = target
        applied.append("wrong_conj_pair")

    # 3a. "Vì / Bởi vì / Do ... nhưng ..." -> "... nên ..."
    #     Chỉ áp dụng khi "vì/do" mở đầu mệnh đề (đầu câu hoặc sau dấu câu). "vì" giữa câu thường là
    #     mệnh đề phụ của vế trước ("tự tin vì thi tốt nhưng lại điểm thấp") nên "nhưng" là đúng.
    vi_pos = None
    for p, w in enumerate(act_low):
        if w in ("vì", "do") and _clause_initial(act_low, p, allow_prefix=("bởi",)):
            vi_pos = p
            break
    if vi_pos is not None and "nhưng" in act_low[vi_pos + 1:] and "nên" not in act_low:
        nh = act_low.index("nhưng", vi_pos + 1)
        if not (nh + 1 < len(act_low) and act_low[nh + 1] in CONTRAST_MARKERS):
            _replace_active(nh, "nên")

    # 3b. "Tuy / Mặc dù / Dù ... nên ..." -> "... nhưng ..." (tránh "dù sao", "tuy nhiên", "dù vậy"...
    #     và "nên" là động từ tình thái sau chủ ngữ: "Dù bận, bạn nên ngủ sớm").
    tuy_pos = None
    for p, w in enumerate(act_low):
        if w in ("tuy", "dù") and _clause_initial(act_low, p, allow_prefix=("mặc",)):
            if p + 1 < len(act_low) and act_low[p + 1] in CONCESSIVE_IDIOMS:
                continue
            tuy_pos = p
            break
    if tuy_pos is not None and "nên" in act_low[tuy_pos + 1:] and "nhưng" not in act_low:
        nen = act_low.index("nên", tuy_pos + 1)
        if act_low[nen - 1] not in SUBJECT_PRONOUNS:
            _replace_active(nen, "nhưng")

    # 3c. "Nếu ... nhưng ..." -> "... thì ..." (chỉ khi "nếu" mở đầu mệnh đề)
    np_ = next((p for p, w in enumerate(act_low) if w == "nếu" and _clause_initial(act_low, p)), None)
    if np_ is not None:
        if "nhưng" in act_low[np_ + 1:] and "thì" not in act_low[np_ + 1:]:
            nh = act_low.index("nhưng", np_ + 1)
            _replace_active(nh, "thì")

    # 3d. "Không những / Không chỉ ... nhưng ... còn ..." -> "... mà ... còn ..."
    for k_idx in range(len(act_low) - 1):
        if act_low[k_idx] == "không" and act_low[k_idx + 1] in {"những", "chỉ"}:
            if "nhưng" in act_low[k_idx + 2:] and "còn" in act_low[k_idx + 2:]:
                nh = act_low.index("nhưng", k_idx + 2)
                con = act_low.index("còn", nh + 1) if "còn" in act_low[nh + 1:] else -1
                if con > nh and "mà" not in act_low[k_idx + 2:con]:
                    _replace_active(nh, "mà")
            break

    return toks, keep, applied


def apply_truecase(
    toks: list[str],
    unigram_truecase: set[str],
    phrase_truecase: dict[tuple[str, ...], tuple[str, ...]],
    all_caps: bool = False,
) -> list[str]:
    """Viết hoa tên riêng phổ biến: ưu tiên khớp cụm 2-4 âm tiết, sau đó mới xét âm tiết đơn."""
    if all_caps or not toks:
        return list(toks)
    out: list[str] = []
    i = 0
    n_toks = len(toks)
    while i < n_toks:
        matched = False
        if phrase_truecase:
            for n in (4, 3, 2):
                if i + n <= n_toks:
                    span = toks[i : i + n]
                    key = tuple(t.lower() for t in span)
                    if key in phrase_truecase and not any(is_locked_token(t, all_caps) for t in span):
                        canon = phrase_truecase[key]
                        out.extend(c if orig.islower() else orig for orig, c in zip(span, canon))
                        i += n
                        matched = True
                        break
        if matched:
            continue
        tok = toks[i]
        if (i > 0 and len(tok) > 1 and tok.lower() in unigram_truecase
                and tok.islower() and not is_locked_token(tok, all_caps)):
            out.append(tok[0].upper() + tok[1:])
        else:
            out.append(tok)
        i += 1
    return out


def apply_grammar_rules(toks: list[str]) -> tuple[list[str], list[bool]]:
    """Quy tắc ngữ pháp đơn giản. Trả về (token sau sửa, cờ giữ token)."""
    toks_out, keep, _ = apply_grammar_rules_detailed(toks)
    return toks_out, keep


def fix_punct_spacing(text: str) -> str:
    """Chuẩn hoá khoảng trắng quanh dấu câu (5), bảo vệ URL/email/emoticon."""
    if not text:
        return text
    placeholders: list[str] = []

    def _stash(m):
        placeholders.append(m.group(0))
        return f"\x00URL{len(placeholders) - 1}\x00"

    masked = re.sub(r"https?://\S+|www\.\S+|\S+@\S+\.\S+", _stash, text)
    # Xoá khoảng trắng thừa trước dấu phẩy, chấm, chấm phẩy, chấm hỏi, chấm than, và hai chấm không phải emoticon.
    masked = re.sub(r"\s+([,.;!?])", r"\1", masked)
    masked = re.sub(r"\s+(:)(?![)DPpOo3/\\|*])", r"\1", masked)
    # Dấu lặp: ",," -> ",", ".." -> "." (giữ "...").
    masked = re.sub(r",{2,}", ",", masked)
    masked = re.sub(r"(?<!\.)\.\.(?!\.)", ".", masked)
    # Thiếu khoảng trắng sau dấu phẩy, chấm phẩy, hai chấm trước chữ cái (tránh 12:30, TP.HCM).
    masked = re.sub(r"([,;])([^\W\d_])", r"\1 \2", masked)
    masked = re.sub(r"(:)(?![)DPpOo3/\\|*])([^\W\d_])", r"\1 \2", masked)
    for idx, val in enumerate(placeholders):
        masked = masked.replace(f"\x00URL{idx}\x00", val)
    return masked


def fix_casing_punct(text: str) -> str:
    text = fix_punct_spacing(text.strip())
    if not text:
        return text
    toks_raw = tokenize(text)
    if not is_all_caps_sentence(toks_raw):
        text = re.sub(r"(^|[.!?]\s+)([^\W\d_])", lambda m: m.group(1) + m.group(2).upper(), text)
    toks = tokenize(text)
    last = toks[-1] if toks else ""
    if is_word(last) and not is_protected(last):
        low = {t.lower() for t in toks}
        if last.lower() in QUESTION_END and ("có" in low or last.lower() in {"chưa", "nhỉ", "hả", "chứ"}):
            text += "?"
        elif len(toks) >= 6 and not (low & INFORMAL_MARKERS) and not any(t.lower() in ABBREVIATIONS for t in toks):
            text += "."
    return text
