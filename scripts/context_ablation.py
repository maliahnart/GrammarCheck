"""Bóc tách thí nghiệm ngữ cảnh (KB7) theo từng bước của quy trình sửa đầu cuối.

Trên 100 câu test (50 cặp tương phản), với mỗi cấu hình ngữ cảnh (không ngữ cảnh, TF-IDF ω=64,
CBOW ω=16, TF-IDF+CBOW ω=256 — các ω đã chọn trên tập dev), đo riêng cho "token nhập nhằng"
(vị trí mà hai phương án của cặp khác nhau):
  (a) phát hiện: bộ phát hiện đánh dấu token này là nghi lỗi (hoặc cả câu vào chế độ phục hồi dấu);
  (b) sinh ứng viên: ít nhất một ứng viên trong tập ứng viên có đúng từ đích tại vị trí này;
  (c) xếp hạng: ứng viên điểm cao nhất (trước lớp bảo toàn) có đúng từ đích;
  (d) sau lớp bảo toàn: bản đã qua lớp bảo toàn của ứng viên điểm cao nhất còn giữ từ đích;
  (e) đầu ra: câu cuối cùng (sau cổng nâng hạng so với phương án ML) có đúng từ đích;
  (f) các token ngoài vị trí nhập nhằng đều đúng (riêng token đầu câu được ghi ở first_token_ok);
  (g) khớp cả câu với đáp án.
Kết quả: outputs/metrics/context_ablation.json (trong GC_ROOT, mặc định là thư mục repo này).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("GC_ROOT", HERE))
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "scripts"))

from evaluate_phase2 import probe_ranking, read_rows  # noqa: E402
from experimental_core.lexicon import PhraseLexicon  # noqa: E402
from experimental_phase2.cbow_context import CBOWContextIndex, HybridContextIndex  # noqa: E402
from experimental_phase2.context import ContextIndex  # noqa: E402
from experimental_phase2.engine import Phase2Corrector, Phase2Policy, accents_only  # noqa: E402
from inference import get_model  # noqa: E402
from vn_text import eval_form, tokenize  # noqa: E402


def focus(row):
    a, b = (tokenize(c) for c in row["choices"])
    tgt = tokenize(row["target"])
    pos = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    return pos, [tgt[i] for i in pos]


def has_gold(text, pos, gold):
    toks = tokenize(text)
    return all(i < len(toks) and toks[i] == g for i, g in zip(pos, gold))


def nonfocus_ok(text, target, pos):
    a, b = tokenize(text), tokenize(target)
    return len(a) == len(b) and all(x == y for i, (x, y) in enumerate(zip(a, b)) if i not in pos)


def trace(engine, analysis, policy):
    """Bản sao Phase2Corrector.decide, giữ lại ứng viên điểm cao nhất trước và sau lớp bảo toàn."""
    anchor, anchor_edits = engine._render(analysis, analysis["anchor_edits"], policy)
    context_available = analysis["context"]["available"] and policy.context_weight > 0
    restore = analysis["route"]["diacritic_ratio"] < 0.2
    profile = analysis.get("_context_profile")
    anchor_context = profile.score(anchor) if profile else 0.0
    rendered = []
    for candidate in analysis["candidates"]:
        permit = (context_available and restore and candidate["context_score"] - anchor_context >= policy.promotion_margin
                  and accents_only(analysis["normalized"], candidate["text"]))
        supported, original_supported = set(), set()
        if permit:
            for p in candidate["edits"]:
                if p["kind"] != "diacritic" or p["locked"]:
                    continue
                competing = next((e["replacement"] for e in analysis["anchor_edits"]
                                  if e["start"] == p["start"] and e["end"] == p["end"]
                                  and e["base_accepted"] and not e["locked"]), p["source"])
                if profile.score(p["replacement"]) - profile.score(competing) >= policy.promotion_margin:
                    supported.add((p["start"], p["end"]))
                    bd = lambda n: analysis["boundaries"].get(n, analysis["boundaries"].get(str(n)))
                    original_supported.add((bd(p["start"]), bd(p["end"])))
        value, edits = engine._render(analysis, candidate["edits"], policy, contextual_spans=supported)
        if permit:
            value, edits = engine._merge_with_anchor(analysis["input"], edits, anchor_edits, original_supported)
        safe_context = profile.score(value) if profile else 0.0
        safe_local = engine.base._score(analysis["normalized"], value)
        raw_score = candidate["local_score"] + policy.context_weight * candidate["context_score"]
        rendered.append({"raw_text": candidate["text"], "safe_text": value, "raw_score": raw_score,
                         "permit": permit and safe_context - anchor_context >= policy.promotion_margin,
                         "score": safe_local + policy.context_weight * safe_context})
    best_raw = max(rendered, key=lambda c: (c["raw_score"], c["raw_text"]))
    rendered.sort(key=lambda c: (-c["score"], c["safe_text"]))
    best = rendered[0]
    promoted = bool(best["permit"] and best["safe_text"] != anchor)
    return {"pool": [c["raw_text"] for c in rendered], "best_raw": best_raw, "best": best,
            "anchor": anchor, "output": best["safe_text"] if promoted else anchor, "promoted": promoted}


def main():
    t0 = time.perf_counter()
    config = json.loads((HERE / "configs/experimental_phase2.json").read_text())
    margin = json.loads((ROOT / "outputs/experimental/phase2/selected_policy.json").read_text())["policy"]["realword_margin"]
    test = read_rows(HERE / "data/experimental/phase2/context_test.jsonl")
    meta = {"corpus_path": config["corpus"], "fit_sources": [config["corpus"]], "label_files_used": []}
    tfidf = ContextIndex.build(HERE / config["corpus"], meta, config["index"])
    cbow = CBOWContextIndex.build(HERE / config["corpus"], HERE / "models/cbow_lm.pt", config["index"])
    model, lexicon = get_model("ml"), PhraseLexicon.load(HERE / config["wordlist"])
    setups = [("no_context", tfidf, 0.0, False), ("tfidf", tfidf, 64.0, True), ("cbow", cbow, 16.0, True),
              ("tfidf_cbow", HybridContextIndex(tfidf, cbow, alpha_cbow=0.25), 256.0, True)]
    result = {"n": len(test), "realword_margin": margin, "setups": {}}
    for name, idx, w, use_ctx in setups:
        eng = Phase2Corrector(model, lexicon, config, idx)
        pol = Phase2Policy(realword_margin=margin, context_weight=w, promotion_margin=config["context_promotion_margin"])
        counts = dict.fromkeys(["detected", "gold_in_pool", "top_raw_gold", "top_after_preserve_gold",
                                "promoted", "output_gold", "anchor_gold", "nonfocus_ok", "first_token_ok", "exact"], 0)
        rows = []
        for r in test:
            pos, gold = focus(r)
            kw = {"previous": r["previous"], "following": r["next"]} if use_ctx else {}
            an = eng.analyze(r["input"], **kw)
            src = an["normalized"]
            probs = [p for _, p in model.detect(src)]
            restore = eng.base.route(src)["mode"] == "suspected_undiacritized"
            det = all(restore or (i < len(probs) and probs[i] >= model.threshold) for i in pos)
            tr = trace(eng, an, pol)
            flags = {"detected": det,
                     "gold_in_pool": any(has_gold(t, pos, gold) for t in tr["pool"]),
                     "top_raw_gold": has_gold(tr["best_raw"]["raw_text"], pos, gold),
                     "top_after_preserve_gold": has_gold(tr["best"]["safe_text"], pos, gold),
                     "promoted": tr["promoted"],
                     "output_gold": has_gold(tr["output"], pos, gold),
                     "anchor_gold": has_gold(tr["anchor"], pos, gold),
                     "nonfocus_ok": nonfocus_ok(tr["output"], r["target"], pos),
                     "first_token_ok": tokenize(tr["output"])[:1] == tokenize(r["target"])[:1],
                     "exact": eval_form(tr["output"]) == eval_form(r["target"])}
            for k, v in flags.items():
                counts[k] += bool(v)
            rows.append({"id": r["id"], "output": tr["output"], **flags})
        ranking = probe_ranking(eng, test, w)["accuracy"] if use_ctx else probe_ranking(eng, test, 0)["accuracy"]
        result["setups"][name] = {"omega": w, "counts": counts, "ranking_given_choices": ranking, "per_sentence": rows}
        print(name, w, counts, "xếp hạng khi biết phương án:", ranking, flush=True)
    result["seconds"] = time.perf_counter() - t0
    (ROOT / "outputs/metrics/context_ablation.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
