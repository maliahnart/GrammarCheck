"""Thử nghiệm so sánh 4 chế độ đặc trưng cho bộ phát hiện lỗi (Detector):
  1. tfidf_only        : TF-IDF n-gram ký tự + đặc trưng bản thân token (KHÔNG ngữ cảnh xung quanh)
  2. cbow_only         : CHỈ xác suất/độ tương thích CBOW từ các từ xung quanh (KHÔNG TF-IDF)
  3. tfidf_bigram      : TF-IDF + đặc trưng bigram ngữ cảnh xung quanh (mô hình ML mặc định)
  4. tfidf_bigram_cbow : Kết hợp đầy đủ TF-IDF + bigram ngữ cảnh + CBOW xung quanh

Đo trên cả phát hiện lỗi cấp token (Precision, Recall, F1; tách riêng lỗi OOV vs từ hợp lệ sai ngữ cảnh)
và hiệu quả sửa lỗi đầu cuối (WER, Exact Match, F0.5, giữ câu đúng) trên test, test_vsec,
test_independent_real và test_hard_clean.
"""
from __future__ import annotations

import json
import sys
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baseline_ml import MLCorrector, token_labels  # noqa: E402
from cbow_model import CBOWModel  # noqa: E402
from evaluate import compute_metrics  # noqa: E402
from preservation import preserve  # noqa: E402
from vn_text import is_word, tokenize  # noqa: E402


def read_jsonl(p: Path):
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def detector_breakdown(model: MLCorrector, records: list[dict], thr: float) -> dict:
    """Đo Precision/Recall/F1 phát hiện cấp token, tách riêng OOV typo và lỗi từ hợp lệ (real-word)."""
    tp = fp = fn = 0
    oov_tp = oov_tot = 0
    rw_tp = rw_tot = 0
    for r in records:
        inp_toks = tokenize(r["input"])
        tgt_toks = tokenize(r["target"])
        gold = token_labels([t.lower() for t in inp_toks], [t.lower() for t in tgt_toks])
        probs = model.detect(r["input"])
        for i, (tok, p) in enumerate(probs):
            if not is_word(tok):
                continue
            pred = int(p >= thr)
            g = gold[i] if i < len(gold) else 0
            if pred and g:
                tp += 1
            elif pred and not g:
                fp += 1
            elif not pred and g:
                fn += 1
            if g:
                if model.in_dict(tok):
                    rw_tot += 1
                    rw_tp += pred
                else:
                    oov_tot += 1
                    oov_tp += pred
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "tok_precision": prec,
        "tok_recall": rec,
        "tok_f1": f1,
        "oov_error_recall": oov_tp / oov_tot if oov_tot else None,
        "oov_error_count": oov_tot,
        "realword_error_recall": rw_tp / rw_tot if rw_tot else None,
        "realword_error_count": rw_tot,
    }


def main():
    t0 = time.time()
    base_ml = MLCorrector.load(ROOT / "models/ml_baseline.pkl")
    cbow = CBOWModel.load(ROOT / "models/cbow_lm.pt")
    train = read_jsonl(ROOT / "data/train.jsonl")
    val = read_jsonl(ROOT / "data/val.jsonl")[:400]
    pairs = [(r["input"], r["target"]) for r in train]

    eval_sets = {
        s: read_jsonl(ROOT / f"data/{s}.jsonl")
        for s in ["test", "test_vsec", "test_independent_real", "test_hard_clean"]
    }

    modes = ["tfidf_only", "cbow_only", "tfidf_bigram", "tfidf_bigram_cbow"]
    results = {"cbow_meta": cbow.meta, "modes": {}}

    for mode in modes:
        ts = time.time()
        m = MLCorrector(top_k=base_ml.top_k, beam=base_ml.beam, feature_mode=mode,
                        cbow=(cbow if "cbow" in mode else None))
        # Tái sử dụng đúng lexicon + bigram LM của checkpoint thống nhất, chỉ huấn luyện lại detector.
        m.lm = base_ml.lm
        m.vocab = base_ml.vocab
        m.index = base_ml.index
        m.truecase = base_ml.truecase
        m.candidates = lru_cache(maxsize=65536)(m.candidates)
        info = m.fit_detector(pairs, max_tokens=400_000)

        best = None
        for thr in (0.35, 0.45, 0.6):
            for w in (1.2, 2.0, 3.0):
                m.threshold, m.w_channel = thr, w
                vm = compute_metrics(val, [m.correct(r["input"]) for r in val])
                if best is None or vm["wer_after"] < best[0]:
                    best = (vm["wer_after"], thr, w)
        m.threshold, m.w_channel = best[1], best[2]

        mode_res = {
            "detector_info": info,
            "chosen": {"threshold": m.threshold, "w_channel": m.w_channel},
            "train_seconds": round(time.time() - ts, 2),
            "sets": {},
        }
        for sname, recs in eval_sets.items():
            raws = m.correct_batch([r["input"] for r in recs])
            finals = [preserve(r["input"], p, vocab=m.vocab, lm=m.lm)["text"]
                      if False else preserve(r["input"], p)["text"] for r, p in zip(recs, raws)]
            cm = compute_metrics(recs, finals)
            det = detector_breakdown(m, recs, m.threshold)
            mode_res["sets"][sname] = {"e2e_preserve": cm, "detector": det}
            print(f"[{mode:<18}] {sname:<22} detF1={det['tok_f1']:.4f} "
                  f"rwRec={det['realword_error_recall'] if det['realword_error_recall'] is not None else -1:.4f} "
                  f"oovRec={det['oov_error_recall'] if det['oov_error_recall'] is not None else -1:.4f} "
                  f"WER={cm['wer_after']:.4f} EM={cm['exact_match']:.4f} keep={cm['clean_kept_rate']}", flush=True)
        results["modes"][mode] = mode_res

    out = ROOT / "outputs/metrics/cbow_vs_tfidf_detector.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
