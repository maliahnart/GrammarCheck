"""Chạy lại thí nghiệm ngữ cảnh câu lân cận (KB7) trong môi trường đánh giá chung (macOS, CPU).

Tái lập phần so sánh Không ngữ cảnh / TF-IDF / CBOW / TF-IDF+CBOW của scripts/evaluate_phase2.py
mà không chạy lại hồi quy trên các tập test chính và không ghi đè outputs/experimental/phase2/.
Chỉ mục TF-IDF và CBOW được dựng lại từ corpus huấn luyện trong lượt này.
Quy tắc chọn: ω chọn trên 15 cặp dev theo độ chính xác xếp hạng (hòa thì ω nhỏ hơn), đóng băng rồi mới chấm 50 cặp test.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_phase2 import probe_ranking, read_rows  # noqa: E402
from experimental_phase2.cbow_context import CBOWContextIndex, HybridContextIndex  # noqa: E402
from experimental_phase2.context import ContextIndex  # noqa: E402
from experimental_phase2.engine import Phase2Corrector, Phase2Policy  # noqa: E402
from experimental_core.lexicon import PhraseLexicon  # noqa: E402
from inference import get_model  # noqa: E402
from vn_text import eval_form  # noqa: E402

CONFIG = ROOT / "configs/experimental_phase2.json"
OUT = ROOT / "outputs/metrics/phase2_cbow_vs_tfidf.json"
LOG = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def log(pct: int, msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} [{pct:3d}%] {msg}"
    print(line, flush=True)
    if LOG:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def main() -> None:
    global LOG
    LOG = ROOT / f"outputs/run_logs/{time.strftime('%Y%m%d-%H%M%S')}_context_mac.log"
    config = json.loads(CONFIG.read_text())
    margin = json.loads((ROOT / "outputs/experimental/phase2/selected_policy.json").read_text())["policy"]["realword_margin"]
    dev = read_rows(ROOT / "data/experimental/phase2/context_dev.jsonl")
    test = read_rows(ROOT / "data/experimental/phase2/context_test.jsonl")
    log(5, f"dựng chỉ mục TF-IDF từ {config['corpus']}")
    meta = {"corpus_path": config["corpus"], "corpus_sha256": sha(ROOT / config["corpus"]),
            "fit_sources": [config["corpus"]], "label_files_used": []}
    tfidf = ContextIndex.build(ROOT / config["corpus"], meta, config["index"])
    log(25, "dựng chỉ mục CBOW")
    cbow = CBOWContextIndex.build(ROOT / config["corpus"], ROOT / "models/cbow_lm.pt", config["index"])
    both = HybridContextIndex(tfidf, cbow, alpha_cbow=0.25)
    model, lexicon = get_model("ml"), PhraseLexicon.load(ROOT / config["wordlist"])
    base = Phase2Corrector(model, lexicon, config, tfidf)
    base.correct("Tôi đi học.")

    def backend(name, idx, pct):
        eng = Phase2Corrector(model, lexicon, config, idx)
        grid = lambda rows: [{"weight": w, **{k: v for k, v in probe_ranking(eng, rows, w).items() if k != "predictions"}}
                             for w in config["context_weight_grid"]]
        dev_grid = grid(dev)
        best_w = max(dev_grid, key=lambda x: (x["accuracy"], -x["weight"]))["weight"]
        test_grid = grid(test)
        frozen = probe_ranking(eng, test, best_w)
        pol = Phase2Policy(realword_margin=margin, context_weight=best_w, promotion_margin=config["context_promotion_margin"])
        e2e = [eng.correct(r["input"], previous=r["previous"], following=r["next"], policy=pol) for r in test]
        acc = sum(eval_form(o["output"]) == eval_form(r["target"]) for o, r in zip(e2e, test)) / len(test)
        log(pct, f"{name}: ω={best_w} xếp hạng={frozen['accuracy']:.2f} cặp={frozen['contrast_pairs_both_correct']}/50 đầu cuối={acc:.2f}")
        return {"frozen_weight": best_w, "dev_grid": dev_grid, "test_grid": test_grid,
                "frozen_test_ranking": {k: v for k, v in frozen.items() if k != "predictions"},
                "end_to_end_accuracy": acc}

    t0 = time.perf_counter()
    no_ctx = probe_ranking(base, test, 0)
    pol0 = Phase2Policy(realword_margin=margin, context_weight=0, promotion_margin=config["context_promotion_margin"])
    e2e0 = sum(eval_form(base.correct(r["input"], policy=pol0)["output"]) == eval_form(r["target"]) for r in test) / len(test)
    log(40, f"không ngữ cảnh: xếp hạng={no_ctx['accuracy']:.2f} đầu cuối={e2e0:.2f}")
    import sklearn, torch, numpy
    result = {
        "n_dev": len(dev), "n_test": len(test), "omega_grid": config["context_weight_grid"],
        "no_context": {"ranking_accuracy": no_ctx["accuracy"], "contrast_pairs_both_correct": no_ctx["contrast_pairs_both_correct"],
                       "n_contrast_pairs": no_ctx["n_contrast_pairs"], "end_to_end_accuracy": e2e0},
        "tfidf": backend("tfidf", tfidf, 60),
        "cbow": backend("cbow", cbow, 80),
        "tfidf_cbow": backend("tfidf+cbow", both, 95),
        "environment": {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
                        "python": platform.python_version(), "device": "cpu", "torch": torch.__version__,
                        "sklearn": sklearn.__version__, "numpy": numpy.__version__,
                        "ml_baseline_sha256": sha(ROOT / "models/ml_baseline.pkl"),
                        "cbow_sha256": sha(ROOT / "models/cbow_lm.pt"),
                        "corpus_sha256": meta["corpus_sha256"],
                        "context_dev_sha256": sha(ROOT / "data/experimental/phase2/context_dev.jsonl"),
                        "context_test_sha256": sha(ROOT / "data/experimental/phase2/context_test.jsonl"),
                        "realword_margin": margin, "seconds": time.perf_counter() - t0},
        "note": "Chạy lại trên môi trường đánh giá chung bằng scripts/rerun_context_mac.py; thay kết quả lượt GPU trước.",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(100, f"đã ghi {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
