"""Vẽ toàn bộ biểu đồ chất lượng cao từ outputs/metrics/*.json -> outputs/figures/*.png."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MET, FIG = ROOT / "outputs/metrics", ROOT / "outputs/figures"

MODELS = ["ml", "bilstm", "transformer", "hybrid"]
NAMES = {
    "ml": "ML Baseline",
    "bilstm": "BiLSTM + Attn",
    "transformer": "ViT5",
    "hybrid": "Hybrid (ViT5+ML)",
}
COLORS = {
    "ml": "#2563eb",
    "bilstm": "#ea580c",
    "transformer": "#0d9488",
    "hybrid": "#155e49",
}
SET_NAMES = {
    "test": "Giả lập\n(n=1.653)",
    "test_vsec": "VSEC\n(n=1.000)",
    "test_real": "Thủ công\n(n=95)",
    "test_independent_real": "Độc lập lỗi thật\n(n=200)",
    "test_hard_clean": "Câu đúng khó\n(n=100)",
}
TEXT, MUTED, GRID = "#0f172a", "#475569", "#e2e8f0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})


def _style(ax, ylabel: str):
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig1_wer_comparison():
    res = json.loads((MET / "all_metrics.json").read_text(encoding="utf-8"))
    sets = [s for s in SET_NAMES if s in res]
    fig, axes = plt.subplots(1, len(sets), figsize=(3.6 * len(sets), 4.0), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, sets):
        x = np.arange(len(MODELS))
        w = 0.36
        before = res[s][MODELS[0]]["raw"].get("wer_before")
        for k, var in enumerate(("raw", "preserve")):
            vals = [res[s][m][var]["wer_after"] * 100 if m in res[s] else np.nan for m in MODELS]
            bars = ax.bar(
                x + (k - 0.5) * w, vals, w - 0.03,
                color=[COLORS[m] for m in MODELS],
                hatch="///" if var == "raw" else None,
                edgecolor="white", linewidth=0.6,
                alpha=0.48 if var == "raw" else 1.0,
            )
            for b, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}",
                            ha="center", va="bottom", fontsize=7.2, color=TEXT)
        if before is not None and before > 0:
            ax.axhline(before * 100, color=MUTED, linestyle="--", linewidth=1)
            ax.text(len(MODELS) - 0.4, before * 100, f"không sửa ({before*100:.1f}%)",
                    ha="right", va="bottom", fontsize=7.5, color=MUTED)
        ax.set_xticks(x, ["ML", "BiLSTM", "ViT5", "Hybrid"], fontsize=8.5)
        ax.set_title(SET_NAMES[s], fontsize=10, fontweight="bold", color=TEXT)
        _style(ax, "WER (%)" if ax is axes[0] else "")
    fig.legend(
        handles=[
            Patch(facecolor="#94a3b8", hatch="///", alpha=0.5, label="Đầu ra thô"),
            Patch(facecolor="#334155", label="+ Lớp bảo toàn văn phong"),
        ],
        loc="upper right", frameon=False, fontsize=8.5, ncol=2,
    )
    fig.suptitle("Tỷ lệ lỗi từ (WER %) trước và sau lớp bảo toàn trên 5 tập dữ liệu (thấp hơn là tốt hơn)",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "fig1_wer_comparison.png", dpi=200)
    # Giữ tương thích tên cũ nếu có tham chiếu
    fig.savefig(FIG / "wer_after.png", dpi=200)
    plt.close(fig)


def fig2_error_type_em():
    res = json.loads((MET / "all_metrics.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
    panel_specs = [("test", "Tập giả lập (n=1.653)"), ("test_independent_real", "Tập lỗi thật độc lập (n=200)")]
    for ax, (sname, title) in zip(axes, panel_specs):
        sdata = res[sname]
        types = list(sdata[MODELS[0]]["preserve"]["exact_by_error_type"].keys())
        counts = sdata[MODELS[0]]["preserve"]["count_by_error_type"]
        x = np.arange(len(types))
        w = 0.2
        for k, m in enumerate(MODELS):
            vals = [sdata[m]["preserve"]["exact_by_error_type"][t] * 100 for t in types]
            bars = ax.bar(x + (k - 1.5) * w, vals, w - 0.02, color=COLORS[m], label=NAMES[m])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=6.8)
        ax.set_xticks(x, [f"{t}\n(n={counts[t]})" for t in types], fontsize=8)
        ax.set_ylim(0, 112)
        _style(ax, "Exact Match (%)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(FIG / "fig2_error_type_em.png", dpi=200)
    fig.savefig(FIG / "exact_by_error_type.png", dpi=200)
    plt.close(fig)


def fig3_hard_clean_vnu():
    vnu = json.loads((MET / "vnu_before_after.json").read_text(encoding="utf-8"))
    all_m = json.loads((MET / "all_metrics.json").read_text(encoding="utf-8"))

    # Lấy kết quả 5 nhóm trên test_hard_clean cho cả 4 mô hình
    hc_rows = [json.loads(l) for l in (ROOT / "data/test_hard_clean.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cat_labels = {
        "acronyms_codes": "Viết tắt &\nMã số",
        "proper_nouns": "Tên riêng",
        "technical_terms": "Thuật ngữ\nCS/NLP",
        "rare_words_reduplications": "Từ hiếm &\nTừ láy",
        "expressive_informal": "Biểu cảm &\nURL",
    }
    cats = list(cat_labels.keys())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.2), gridspec_kw={"width_ratios": [1.5, 1.0]})
    x = np.arange(len(cats))
    w = 0.19
    ml_bef = [vnu["hard_clean_by_category"]["ml_before"][c]["rate"] * 100 for c in cats]
    ml_aft = [vnu["hard_clean_by_category"]["ml_after"][c]["rate"] * 100 for c in cats]
    hy_aft = [vnu["hard_clean_by_category"]["hybrid_after"][c]["rate"] * 100 for c in cats]

    # BiLSTM & ViT5 trên test_hard_clean
    def cat_rates(model_name):
        preds = [json.loads(l) for l in (ROOT / f"outputs/predictions/{model_name}__test_hard_clean.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        out = []
        for c in cats:
            sub = [(g, p) for g, p in zip(hc_rows, preds) if g["category"] == c]
            out.append(sum(p["final"] == g["target"] for g, p in sub) / len(sub) * 100)
        return out

    vit5_r = cat_rates("transformer")
    series = [
        ("ML trước sửa VNU", ml_bef, "#94a3b8", "///"),
        ("ML sau sửa VNU", ml_aft, COLORS["ml"], None),
        ("ViT5 (+ bảo toàn)", vit5_r, COLORS["transformer"], None),
        ("Hybrid (+ bảo toàn)", hy_aft, COLORS["hybrid"], None),
    ]
    for k, (lbl, vals, col, hat) in enumerate(series):
        bars = ax1.bar(x + (k - 1.5) * w, vals, w - 0.02, color=col, hatch=hat, edgecolor="white", label=lbl)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0)
    ax1.set_xticks(x, [cat_labels[c] for c in cats], fontsize=8.5)
    ax1.set_ylim(0, 114)
    _style(ax1, "Tỷ lệ giữ nguyên câu đúng (%)")
    ax1.set_title("Tập 100 câu đúng khó theo 5 nhóm", fontsize=10.5, fontweight="bold")
    ax1.legend(frameon=False, fontsize=7.8, loc="lower right")

    # Panel phải: tổng hợp tỷ lệ giữ câu đúng trước/sau trên 5 tập
    s_keys = ["test", "test_vsec", "test_real", "test_independent_real", "test_hard_clean"]
    s_lbls = ["Giả lập", "VSEC", "Thủ công", "Độc lập", "Đúng khó"]
    x2 = np.arange(len(s_keys))
    w2 = 0.26
    for k, (lbl, field, col) in enumerate([
        ("ML trước sửa", "ml_before", "#94a3b8"),
        ("ML sau sửa", "ml_after", COLORS["ml"]),
        ("Hybrid sau sửa", "hybrid_after", COLORS["hybrid"]),
    ]):
        vals = [vnu["sets"][s][field]["clean_kept_rate"] * 100 for s in s_keys]
        bars = ax2.bar(x2 + (k - 1) * w2, vals, w2 - 0.02, color=col, label=lbl)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0)
    ax2.set_xticks(x2, s_lbls, fontsize=8.5)
    ax2.set_ylim(50, 108)
    _style(ax2, "Clean Kept Rate (%)")
    ax2.set_title("So sánh bảo vệ VNU trước & sau sửa", fontsize=10.5, fontweight="bold")
    ax2.legend(frameon=False, fontsize=7.8, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG / "fig3_hard_clean_vnu.png", dpi=200)
    fig.savefig(FIG / "clean_kept.png", dpi=200)
    plt.close(fig)


def fig4_grammar_breakdown():
    gb = json.loads((MET / "grammar_breakdown.json").read_text(encoding="utf-8"))
    labels = {
        "dup_function_word": "Lặp hư từ\n(đã đã)",
        "redundant_conjunction": "Quan hệ từ thừa\n(nhưng nên)",
        "wrong_conj_pair": "Cặp quan hệ sai\n(vì..nhưng)",
        "redundant_plural_passive": "Số nhiều/bị động\n(các những, được bị)",
        "punct_spacing": "Khoảng trắng\ndấu câu",
        "casing_sentence_punct": "Viết hoa &\nKết câu",
    }
    subs = list(labels.keys())
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    x = np.arange(len(subs))
    w = 0.2
    for k, m in enumerate(MODELS):
        vals = [gb["models"][m][s]["exact_match"] * 100 for s in subs]
        bars = ax.bar(x + (k - 1.5) * w, vals, w - 0.02, color=COLORS[m], label=NAMES[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x, [labels[s] for s in subs], fontsize=8.5)
    ax.set_ylim(0, 115)
    _style(ax, "Tỷ lệ sửa đúng hoàn toàn (%)")
    ax.set_title("Độ chính xác theo 6 nhóm lỗi ngữ pháp trên tập lỗi thật độc lập (n=10 mỗi nhóm)",
                 loc="left", fontsize=10.5, fontweight="bold", pad=22)
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.11))
    fig.tight_layout()
    fig.savefig(FIG / "fig4_grammar_breakdown.png", dpi=200)
    plt.close(fig)


def fig5_cbow_vs_tfidf():
    det = json.loads((MET / "cbow_vs_tfidf_detector.json").read_text(encoding="utf-8"))
    p2 = json.loads((MET / "phase2_cbow_vs_tfidf.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.2))
    # Panel 1: Detector 4 modes on VSEC & Independent Real (tok_f1 and realword_error_recall)
    modes = ["tfidf_only", "cbow_only", "tfidf_bigram", "tfidf_bigram_cbow"]
    m_lbls = ["TF-IDF\n(chỉ từ đó)", "CBOW\n(chỉ xung quanh)", "TF-IDF +\nBigram", "TF-IDF+Bigram\n+CBOW"]
    x = np.arange(len(modes))
    w = 0.26
    vsec_f1 = [det["modes"][m]["sets"]["test_vsec"]["detector"]["tok_f1"] * 100 for m in modes]
    ind_f1 = [det["modes"][m]["sets"]["test_independent_real"]["detector"]["tok_f1"] * 100 for m in modes]
    vsec_rw = [(det["modes"][m]["sets"]["test_vsec"]["detector"]["realword_error_recall"] or 0) * 100 for m in modes]

    for k, (lbl, vals, col) in enumerate([
        ("Token F1 (VSEC)", vsec_f1, "#2563eb"),
        ("Token F1 (Độc lập)", ind_f1, "#155e49"),
        ("Recall lỗi từ hợp lệ (VSEC)", vsec_rw, "#ea580c"),
    ]):
        bars = ax1.bar(x + (k - 1) * w, vals, w - 0.02, color=col, label=lbl)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax1.set_xticks(x, m_lbls, fontsize=8.2)
    ax1.set_ylim(0, 102)
    _style(ax1, "Tỷ lệ (%)")
    ax1.set_title("(a) Bộ phát hiện: Từ đơn lẻ vs Ngữ cảnh xung quanh (TF-IDF vs CBOW)", fontsize=9.8, fontweight="bold")
    ax1.legend(frameon=False, fontsize=7.8, loc="upper left")

    # Panel 2: Phase 2 omega curve on 50 test contrastive pairs (100 sents)
    grid = p2["omega_grid"]
    gx = np.arange(len(grid))
    for key, lbl, col, mk in [
        ("tfidf", "TF-IDF lân cận", "#2563eb", "o"),
        ("cbow", "CBOW ngữ nghĩa", "#ea580c", "s"),
        ("tfidf_cbow", "TF-IDF + CBOW", "#155e49", "^"),
    ]:
        ys = [pt["accuracy"] * 100 for pt in p2[key]["test_grid"]]
        ax2.plot(gx, ys, marker=mk, linewidth=2, color=col, label=lbl)
    ax2.set_xticks(gx, [str(int(w_)) for w_ in grid], fontsize=8.2)
    ax2.set_xlabel("Trọng số ngữ cảnh ω")
    ax2.set_ylim(40, 105)
    _style(ax2, "Độ chính xác xếp hạng trên 50 cặp tương phản (%)")
    ax2.set_title("(b) Phase 2: Ảnh hưởng lưới ω mở rộng (TF-IDF vs CBOW)", fontsize=9.8, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.2, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG / "fig5_cbow_vs_tfidf.png", dpi=200)
    plt.close(fig)


def fig_latency():
    lat = json.loads((MET / "latency.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    rows = [(m, d, lat[m][d], lat[m].get(f"{d}_std", 0.0))
            for m in MODELS if m in lat for d in ("cpu_ms", "gpu_ms") if d in lat[m]]
    y = np.arange(len(rows))
    ax.barh(y, [r[2] for r in rows], xerr=[r[3] for r in rows], color=[COLORS[r[0]] for r in rows], height=0.6, capsize=3)
    for yi, r in zip(y, rows):
        ax.text(r[2] * 1.12, yi, f"{r[2]:.1f} ± {r[3]:.1f} ms", va="center", fontsize=8.2, color=TEXT)
    ax.set_yticks(y, [f"{NAMES[r[0]]} - {'GPU' if r[1] == 'gpu_ms' else 'CPU'}" for r in rows], fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(right=max(r[2] for r in rows) * 4.5)
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("ms / câu (batch = 1, trung bình 3 lượt, thang log)")
    ax.set_title("Độ trễ suy luận trung bình mỗi câu (trên cùng máy Windows 11 + RTX 4050)", loc="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "latency.png", dpi=200)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    if (MET / "all_metrics.json").exists():
        fig1_wer_comparison()
        fig2_error_type_em()
    if (MET / "vnu_before_after.json").exists():
        fig3_hard_clean_vnu()
    if (MET / "grammar_breakdown.json").exists():
        fig4_grammar_breakdown()
    if (MET / "cbow_vs_tfidf_detector.json").exists() and (MET / "phase2_cbow_vs_tfidf.json").exists():
        fig5_cbow_vs_tfidf()
    if (MET / "latency.json").exists():
        fig_latency()
    print("Đã lưu toàn bộ biểu đồ vào", FIG)


if __name__ == "__main__":
    main()
