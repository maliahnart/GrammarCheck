"""Mô hình Word2Vec CBOW (Continuous Bag-of-Words with Negative Sampling) huấn luyện chỉ trên data/lm_corpus.txt.

Dùng để trả lời thực nghiệm hai câu hỏi chuyên môn:
  1. Xác suất/độ tương thích dựa trên các từ xung quanh (surrounding-word context P(w_i | ctx))
     so với xác suất/đặc trưng hình thái của chính token bị lỗi.
  2. So sánh TF-IDF (n-gram ký tự ở bộ phát hiện; từ vựng 1-2 gram ở Phase 2) với CBOW
     (embedding ngữ nghĩa từ các từ xung quanh).
"""
from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vn_text import is_word, tokenize

ROOT = Path(__file__).resolve().parents[1]


class CBOWNet(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int):
        super().__init__()
        self.in_emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.out_emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        nn.init.uniform_(self.in_emb.weight, -0.5 / emb_dim, 0.5 / emb_dim)
        nn.init.zeros_(self.out_emb.weight)
        with torch.no_grad():
            self.in_emb.weight[0].zero_()
            self.out_emb.weight[0].zero_()

    def forward(self, ctx_ids: torch.Tensor, pos_ids: torch.Tensor, neg_ids: torch.Tensor) -> torch.Tensor:
        # ctx_ids: (B, 2*W), pos_ids: (B,), neg_ids: (B, K)
        ctx_vecs = self.in_emb(ctx_ids)  # (B, 2*W, D)
        mask = (ctx_ids != 0).float().unsqueeze(-1)
        ctx_mean = ctx_vecs.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)  # (B, D)
        pos_vec = self.out_emb(pos_ids)  # (B, D)
        neg_vec = self.out_emb(neg_ids)  # (B, K, D)
        pos_score = (ctx_mean * pos_vec).sum(dim=-1)
        neg_score = torch.bmm(neg_vec, ctx_mean.unsqueeze(-1)).squeeze(-1)
        loss = -(F.logsigmoid(pos_score).mean() + F.logsigmoid(-neg_score).sum(dim=-1).mean())
        return loss


class CBOWModel:
    """Wrapper gọn cho suy luận CPU/numpy sau khi huấn luyện CBOW."""

    def __init__(self, word2id: dict[str, int], in_emb: np.ndarray, out_emb: np.ndarray,
                 counts: dict[str, int] | None = None, window: int = 2, meta: dict | None = None):
        self.word2id = word2id
        self.in_emb = in_emb.astype(np.float32)
        self.out_emb = out_emb.astype(np.float32)
        self.counts = counts or {}
        self.window = window
        self.meta = meta or {}
        norms = np.linalg.norm(self.in_emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.in_norm = self.in_emb / norms

    def save(self, path: str | Path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "word2id": self.word2id,
            "in_emb": torch.from_numpy(self.in_emb),
            "out_emb": torch.from_numpy(self.out_emb),
            "counts": self.counts,
            "window": self.window,
            "meta": self.meta,
        }, p)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "CBOWModel":
        p = Path(path) if path else ROOT / "models/cbow_lm.pt"
        ck = torch.load(p, map_location="cpu", weights_only=False)
        return cls(
            word2id=ck["word2id"],
            in_emb=ck["in_emb"].numpy(),
            out_emb=ck["out_emb"].numpy(),
            counts=ck.get("counts", {}),
            window=ck.get("window", 2),
            meta=ck.get("meta", {}),
        )

    def context_vector(self, tokens_low: list[str], idx: int) -> np.ndarray | None:
        """Vector trung bình các từ xung quanh vị trí `idx` (không gồm chính token `idx`)."""
        ids = []
        lo = max(0, idx - self.window)
        hi = min(len(tokens_low), idx + self.window + 1)
        for j in range(lo, hi):
            if j == idx:
                continue
            wid = self.word2id.get(tokens_low[j])
            if wid:
                ids.append(wid)
        if not ids:
            return None
        return self.in_emb[ids].mean(axis=0)

    def surrounding_context_score(self, tokens_low: list[str], idx: int, word: str | None = None) -> float:
        """log sigma(u_w^T v_ctx): điểm tương thích của từ `word` với các từ xung quanh."""
        w = (word if word is not None else tokens_low[idx]).lower()
        wid = self.word2id.get(w)
        if not wid:
            return -6.0
        ctx = self.context_vector(tokens_low, idx)
        if ctx is None:
            return 0.0
        dot = float(np.dot(self.out_emb[wid], ctx))
        dot = max(min(dot, 20.0), -20.0)
        return -math.log1p(math.exp(-dot))

    def best_candidate_cbow_gain(self, tokens_low: list[str], idx: int, candidates: list[str]) -> float:
        """Mức tăng điểm CBOW từ ngữ cảnh xung quanh giữa ứng viên tốt nhất và token hiện tại."""
        ctx = self.context_vector(tokens_low, idx)
        if ctx is None:
            return 0.0
        cur_w = tokens_low[idx].lower()
        cur_id = self.word2id.get(cur_w)
        if cur_id:
            d0 = max(min(float(np.dot(self.out_emb[cur_id], ctx)), 20.0), -20.0)
            s0 = -math.log1p(math.exp(-d0))
        else:
            s0 = -6.0
        best = s0
        for cw in candidates:
            cid = self.word2id.get(cw.lower())
            if cid:
                dc = max(min(float(np.dot(self.out_emb[cid], ctx)), 20.0), -20.0)
                sc = -math.log1p(math.exp(-dc))
                if sc > best:
                    best = sc
        return best - s0

    def sentence_embedding(self, text: str, stop_words: set[str] | None = None) -> np.ndarray | None:
        """Embedding câu chuẩn hoá L2 từ trung bình các từ nội dung (dùng cho truy hồi ngữ cảnh)."""
        toks = [t.lower() for t in tokenize(text) if is_word(t)]
        if stop_words:
            toks = [t for t in toks if t not in stop_words]
        ids = [self.word2id[t] for t in toks if t in self.word2id]
        if not ids:
            return None
        vec = self.in_norm[ids].mean(axis=0)
        n = float(np.linalg.norm(vec))
        return (vec / n) if n > 0 else None


def train_cbow(
    corpus_path: Path | None = None,
    out_path: Path | None = None,
    min_count: int = 3,
    window: int = 2,
    emb_dim: int = 64,
    neg_samples: int = 5,
    epochs: int = 5,
    batch_size: int = 8192,
    lr: float = 0.005,
    seed: int = 42,
) -> CBOWModel:
    """Huấn luyện CBOW trên data/lm_corpus.txt (chỉ dữ liệu huấn luyện)."""
    t0 = time.time()
    cpath = corpus_path or ROOT / "data/lm_corpus.txt"
    opath = out_path or ROOT / "models/cbow_lm.pt"
    torch.manual_seed(seed)
    np.random.seed(seed)

    lines = cpath.read_text(encoding="utf-8").splitlines()
    tokenized: list[list[str]] = []
    counts: Counter[str] = Counter()
    for line in lines:
        toks = [t.lower() for t in tokenize(line) if is_word(t)]
        if len(toks) >= 2:
            tokenized.append(toks)
            counts.update(toks)

    vocab_words = [w for w, c in counts.most_common() if c >= min_count]
    word2id = {"<pad>": 0}
    for w in vocab_words:
        word2id[w] = len(word2id)
    vocab_size = len(word2id)

    # Subsampling từ quá phổ biến theo Mikolov et al. (t = 1e-4) để giảm nhiễu từ chức năng.
    total_toks = sum(counts[w] for w in vocab_words)
    rng = np.random.default_rng(seed)
    keep_prob = np.ones(vocab_size, dtype=np.float32)
    for w, idx in word2id.items():
        if idx == 0:
            continue
        f = counts[w] / max(1, total_toks)
        keep_prob[idx] = min(1.0, (math.sqrt(f / 1e-4) + 1.0) * (1e-4 / f))

    # Tạo toàn bộ cặp (context_2W, target) nhanh bằng mảng numpy.
    ctx_list = []
    tgt_list = []
    ctx_width = 2 * window
    for sent in tokenized:
        ids = [word2id.get(w, 0) for w in sent]
        ids = [wid for wid in ids if wid != 0 and rng.random() < keep_prob[wid]]
        n = len(ids)
        if n < 2:
            continue
        for i, tid in enumerate(ids):
            row = [0] * ctx_width
            pos = 0
            for j in range(i - window, i + window + 1):
                if j == i:
                    continue
                if 0 <= j < n:
                    row[pos] = ids[j]
                pos += 1
            if any(row):
                ctx_list.append(row)
                tgt_list.append(tid)

    ctx_arr = np.asarray(ctx_list, dtype=np.int64)
    tgt_arr = np.asarray(tgt_list, dtype=np.int64)
    n_pairs = len(tgt_arr)

    # Phân phối lấy mẫu âm P(w)^0.75.
    freqs = np.zeros(vocab_size, dtype=np.float64)
    for w, idx in word2id.items():
        if idx > 0:
            freqs[idx] = counts[w] ** 0.75
    neg_probs = freqs / freqs.sum()
    neg_cdf = np.cumsum(neg_probs)
    neg_cdf[-1] = 1.0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = CBOWNet(vocab_size, emb_dim).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    ctx_t = torch.from_numpy(ctx_arr)
    tgt_t = torch.from_numpy(tgt_arr)

    epoch_losses = []
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_pairs)
        total_loss = 0.0
        n_batches = 0
        for s in range(0, n_pairs, batch_size):
            b_idx = perm[s:s + batch_size]
            bc = ctx_t[b_idx].to(device, non_blocking=True)
            bt = tgt_t[b_idx].to(device, non_blocking=True)
            u = rng.random((len(b_idx), neg_samples))
            bn = torch.from_numpy(np.searchsorted(neg_cdf, u).astype(np.int64)).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = net(bc, bt, bn)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_batches += 1
        avg_loss = total_loss / max(1, n_batches)
        epoch_losses.append(avg_loss)
        print(f"CBOW epoch {ep}/{epochs} loss={avg_loss:.4f} ({time.time() - t0:.1f}s)", flush=True)

    model = CBOWModel(
        word2id=word2id,
        in_emb=net.in_emb.weight.detach().cpu().numpy(),
        out_emb=net.out_emb.weight.detach().cpu().numpy(),
        counts={w: counts[w] for w in vocab_words},
        window=window,
        meta={
            "corpus_path": str(cpath.relative_to(ROOT)) if cpath.is_relative_to(ROOT) else str(cpath),
            "n_sentences": len(tokenized),
            "vocab_size": vocab_size,
            "n_pairs": n_pairs,
            "emb_dim": emb_dim,
            "window": window,
            "neg_samples": neg_samples,
            "epochs": epochs,
            "epoch_losses": epoch_losses,
            "train_seconds": time.time() - t0,
            "device": device,
        },
    )
    model.save(opath)
    print(f"Saved CBOW to {opath} (vocab={vocab_size}, pairs={n_pairs}, {opath.stat().st_size / 1e6:.2f} MB)")
    return model


if __name__ == "__main__":
    train_cbow()
