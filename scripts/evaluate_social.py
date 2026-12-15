"""Đánh giá riêng ViLexNorm sau khi chốt phiếu, không ghi đè các bảng cũ."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from itertools import combinations

import numpy as np

from review_social import DEFAULT, ROOT, check_target, sha
from run_bootstrap import paired_bootstrap
from social_eval import SKIP, evaluate

MODELS = ("ml", "bilstm", "transformer", "hybrid")


def read_frozen(folder):
    path, audit = folder / "social_final.jsonl", folder / "audit.json"
    if not path.is_file() or not audit.is_file():
        raise ValueError("Chưa có bản đóng băng. Duyệt, phân xử rồi chạy review_social.py --freeze trước.")
    info = json.loads(audit.read_text(encoding="utf8"))
    if info.get("status") != "frozen" or sha(path) != info.get("data_sha256"):
        raise ValueError("Sai trạng thái hoặc SHA-256 của tập chấm")
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    if not rows or len(rows) != info["n"] or len({x["id"] for x in rows}) != len(rows):
        raise ValueError("Số câu không khớp hoặc ID trùng")
    for row in rows:
        if row.get("review_status") != "adjudicated" or row["error_type"] in SKIP:
            raise ValueError(f"Chưa phân xử câu lỗi {row['id']}")
        check_target(row)
    return rows, info["data_sha256"]


def score(rows, results, n_boot=5000, seed=2026):
    report = {"n_boot": n_boot, "seed": seed, "models": {}, "paired_main": {}}
    stats = {}
    for model, predictions in results.items():
        report["models"][model], stats[model] = evaluate(rows, predictions)
    for a, b in combinations(stats, 2):
        # Original bootstrap uses np.where on both branches for zero edit counts.
        with np.errstate(divide="ignore", invalid="ignore"):
            report["paired_main"][f"{a} - {b}"] = paired_bootstrap(stats[a], stats[b], n_boot, seed)
    return report


def run(folder, dest, models, device, mode="default"):
    rows, digest = read_frozen(folder)
    from inference import correct_texts, get_model, load_config
    import platform
    import sklearn
    import torch
    import transformers

    dest.mkdir(parents=True, exist_ok=False)
    cfg = load_config()
    meta = {"dataset_sha256": digest, "normalize_abbrev": True, "preserve_style": True, "mode": mode,
            "device": device, "python": platform.python_version(), "torch": torch.__version__,
            "sklearn": sklearn.__version__, "transformers": transformers.__version__,
            "checkpoint_sha256": {m: sha(ROOT / cfg[m]["model_path"]) for m in ("ml", "bilstm")
                                  if m in models or (m == "ml" and (ROOT / cfg[m]["model_path"]).is_file())}}
    import progress
    progress.start_step(len(models) * len(rows))
    results = {}
    for name in models:
        with progress.track(f"{name} | ViLexNorm | {mode}", len(rows)):
            output = correct_texts([x["input"] for x in rows], model=name, device=device,
                                   normalize_abbrev=True, preserve_style=True, mode=mode)
        if len(output) != len(rows):
            raise ValueError(f"{name} trả thiếu hoặc thừa câu")
        if name in {"transformer", "hybrid"}:
            tf = get_model("transformer", device)
            meta["vit5_revision"] = getattr(tf.model.config, "_commit_hash", None)
        results[name] = {}
        with (dest / f"{name}__social_final.jsonl").open("x", encoding="utf8") as f:
            for row, out in zip(rows, output):
                if row["input"] != out["input"]:
                    raise ValueError(f"Sai thứ tự dự đoán {name} ở {row['id']}")
                results[name][row["id"]] = out["output"]
                f.write(json.dumps({**row, "raw": out["raw_output"], "final": out["output"]},
                                   ensure_ascii=False) + "\n")
    report = {"run": meta, **score(rows, results)}
    (dest / "scores.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
                                      encoding="utf8")
    print(dest / "scores.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=DEFAULT / "frozen")
    parser.add_argument("--out", type=Path, default=DEFAULT / "results_social")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--mode", choices=("default", "comment"), default="default",
                        help="Chế độ bảo toàn: comment giữ chữ đầu, dấu kết câu và biểu cảm như câu gốc")
    args = parser.parse_args()
    try:
        run(args.frozen, args.out, args.models, args.device, args.mode)
    except (FileExistsError, ValueError) as error:
        parser.error(str(error))
