"""Chấm bình luận ViLexNorm. Không thay đổi quy ước của các tập cũ."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from itertools import combinations

from evaluate import _edits
from vn_text import edit_distance, nfc, tokenize

LABELS = {
    "Chính tả": "spelling", "Dấu tiếng Việt": "diacritic", "Viết tắt": "abbreviation",
    "Khẩu ngữ": "informal_variant", "Viết hoa": "casing", "Dấu câu": "punctuation",
    "Ngữ pháp": "grammar", "Hỗn hợp": "mixed", "Câu đúng": "none", "Loại": "exclude",
}
SKIP = {"none", "exclude"}
INITIAL = re.compile(r"[^\W\d_]", re.UNICODE)
END = re.compile(r"[.!?…]+$")


def boundaries(text):
    text = nfc(text).strip()
    letter, mark = INITIAL.search(text), END.search(text)
    return (letter[0].isupper() if letter else None, mark[0] if mark else "")


def relaxed(text):
    """Ignore only the first letter's case and terminal punctuation, preserving emoticons."""
    text = END.sub("", nfc(text).strip()).rstrip()
    return INITIAL.sub(lambda m: m[0].lower(), text, count=1)


def references(row):
    alt = row.get("alt_targets", [])
    if not isinstance(alt, list) or not all(isinstance(t, str) and t.strip() for t in [row["target"], *alt]):
        raise ValueError(f"Đáp án không hợp lệ ở {row['id']}")
    return [row["target"], *alt]


def sentence_stats(row, prediction, strict=False):
    """(EM, token errors, reference length, TP, FP, FN) for corpus scoring and resampling."""
    form = nfc if strict else relaxed
    source, hyp = form(row["input"]), form(prediction)
    st, ht = tokenize(source), tokenize(hyp)
    refs = [form(ref) for ref in references(row)]
    # One consistent reference per hypothesis. Break ties by character edits, then file order.
    target = min(refs, key=lambda t: (edit_distance(ht, tokenize(t)), edit_distance(hyp, t)))
    tt = tokenize(target)
    gold, proposed = _edits(st, tt), _edits(st, ht)
    return (int(hyp == target), edit_distance(ht, tt), max(1, len(tt)),
            len(gold & proposed), len(proposed - gold), len(gold - proposed))


def aggregate(stats):
    em, errors, length, tp, fp, fn = map(sum, zip(*stats))
    return {"n": len(stats), "exact_match": em / len(stats), "wer": errors / length,
            "edit_f05": 5 * tp / (5 * tp + 4 * fp + fn) if tp + fp + fn else None}


def evaluate(rows, predictions):
    """predictions maps record ID to final string, never align by file position."""
    ids = [r["id"] for r in rows]
    if not rows or len(set(ids)) != len(ids) or set(ids) != set(predictions):
        raise ValueError("Tập rỗng, ID trùng hoặc dự đoán không khớp ID")
    groups = defaultdict(list)
    main, strict, grammar = [], [], []
    casing = punctuation = 0
    for r in rows:
        pred = predictions[r["id"]]
        stats = sentence_stats(r, pred)
        main.append(stats)
        strict.append(sentence_stats(r, pred, strict=True))
        start, end = boundaries(r["input"])
        pred_start, pred_end = boundaries(pred)
        casing += start != pred_start
        punctuation += end != pred_end
        tags = set(r["error_types"]) | {r["error_type"]}
        if "grammar" in tags:
            grammar.append({"id": r["id"], "input": r["input"], "accepted": references(r),
                            "prediction": pred, "match": bool(stats[0])})
        for label in tags - {"grammar", "mixed"}:
            groups[label].append(stats)
    return {"main": aggregate(main), "strict": aggregate(strict),
            "format_changes_vs_input": {"initial_case": casing, "final_punctuation": punctuation},
            "by_tag": {k: aggregate(v) for k, v in sorted(groups.items())},
            "grammar_examples": grammar}, main


def kappa(pairs):
    """Return None when no pairs or when marginal agreement is always 1."""
    n = len(pairs)
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(left[k] * right[k] for k in left)
    observed = n * sum(a == b for a, b in pairs)
    return (observed - expected) / (n * n - expected) if expected < n * n else None


def same_answer(a, b):
    if "exclude" in (a["error_type"], b["error_type"]):
        return None
    x, y = ([relaxed(s) for s in references(r)] for r in (a, b))
    return x[0] in y or y[0] in x


def agreement(reviews):
    result = {}
    for a, b in combinations(sorted(reviews), 2):
        shared = sorted(reviews[a].keys() & reviews[b].keys())
        pairs = [(reviews[a][key], reviews[b][key]) for key in shared]
        types = [(x["error_type"], y["error_type"]) for x, y in pairs]
        matches = [same_answer(x, y) for x, y in pairs]
        scored = [value for value in matches if value is not None]
        result[f"{a}-{b}"] = {
            "n": len(shared), "n_answers": len(scored),
            "answer_agreement": sum(scored) / len(scored) if scored else None,
            "kappa_type": kappa(types),
            "kappa_has_error": kappa([(x not in SKIP, y not in SKIP) for x, y in types]),
        }
    return result
