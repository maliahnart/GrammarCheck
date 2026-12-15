"""So sánh TF-IDF với CBOW (train-only trên data/lm_corpus.txt) cho xếp hạng ngữ cảnh Phase 2."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cbow_model import CBOWModel  # noqa: E402
from .context import STOP_WORDS  # noqa: E402

STOP_SET = set(STOP_WORDS)


@dataclass
class CBOWContextProfile:
    cbow: CBOWModel
    vector: np.ndarray | None
    reason: str
    neighbors: list

    @property
    def available(self) -> bool:
        return self.vector is not None

    def score(self, text: str) -> float:
        if self.vector is None:
            return 0.0
        vec = self.cbow.sentence_embedding(text, stop_words=STOP_SET)
        if vec is None:
            return 0.0
        return float(np.dot(vec, self.vector))

    def describe(self) -> dict:
        return {
            "available": self.available,
            "method": "train_only_cbow_context_centroid",
            "reason": self.reason,
            "neighbor_count": len(self.neighbors),
            "calibrated_probability": False,
        }


class CBOWContextIndex:
    """Truy hồi láng giềng ngữ nghĩa & tính điểm ngữ cảnh bằng CBOW huấn luyện trên lm_corpus."""

    def __init__(self, cbow: CBOWModel, sent_vecs: np.ndarray | None = None, options: dict | None = None):
        self.cbow = cbow
        self.sent_vecs = sent_vecs
        self.options = options or {}

    @classmethod
    def build(cls, corpus_path: Path, cbow_path: Path | None = None, options: dict | None = None) -> "CBOWContextIndex":
        cbow = CBOWModel.load(cbow_path)
        options = options or {}
        lines = Path(corpus_path).read_text(encoding="utf-8").splitlines()
        dim = cbow.in_norm.shape[1]
        vecs = np.zeros((len(lines), dim), dtype=np.float32)
        for i, line in enumerate(lines):
            v = cbow.sentence_embedding(line, stop_words=STOP_SET)
            if v is not None:
                vecs[i] = v
        return cls(cbow, vecs, options)

    def profile(self, previous: str = "", following: str = "") -> CBOWContextProfile:
        q = f"{previous} {following}".strip()
        if not q:
            return CBOWContextProfile(self.cbow, None, "No neighboring context supplied.", [])
        qvec = self.cbow.sentence_embedding(q, stop_words=STOP_SET)
        if qvec is None:
            return CBOWContextProfile(self.cbow, None, "Context has no indexed CBOW content words.", [])
        neighbors = []
        target_vec = qvec
        if self.sent_vecs is not None and len(self.sent_vecs):
            sims = self.sent_vecs @ qvec
            min_sim = float(self.options.get("minimum_similarity", 0.35))
            k = int(self.options.get("neighbors", 64))
            idx = np.where(sims >= min_sim)[0]
            if len(idx):
                top = idx[np.argsort(-sims[idx])[:k]]
                w = sims[top].astype(np.float32)
                centroid = (w[:, None] * self.sent_vecs[top]).sum(axis=0)
                # Kết hợp trực tiếp vector ngữ cảnh lân cận và tâm cụm câu láng giềng.
                comb = 0.5 * qvec + 0.5 * (centroid / max(1e-8, float(np.linalg.norm(centroid))))
                nrm = float(np.linalg.norm(comb))
                if nrm > 0:
                    target_vec = comb / nrm
                neighbors = [{"corpus_row": int(r), "similarity": float(sims[r])} for r in top[:5]]
        return CBOWContextProfile(
            self.cbow,
            target_vec,
            "Semantic embedding support from train-only CBOW.",
            neighbors,
        )


@dataclass
class HybridContextProfile:
    tfidf_profile: object
    cbow_profile: CBOWContextProfile
    alpha_cbow: float = 0.25

    @property
    def available(self) -> bool:
        return bool(self.tfidf_profile.available or self.cbow_profile.available)

    def score(self, text: str) -> float:
        s_tf = self.tfidf_profile.score(text) if self.tfidf_profile.available else 0.0
        s_cb = self.cbow_profile.score(text) if self.cbow_profile.available else 0.0
        return s_tf + self.alpha_cbow * s_cb

    def describe(self) -> dict:
        return {
            "available": self.available,
            "method": "train_only_tfidf_plus_cbow",
            "alpha_cbow": self.alpha_cbow,
            "tfidf": self.tfidf_profile.describe(),
            "cbow": self.cbow_profile.describe(),
        }


class HybridContextIndex:
    def __init__(self, tfidf_index, cbow_index: CBOWContextIndex, alpha_cbow: float = 0.25):
        self.tfidf_index = tfidf_index
        self.cbow_index = cbow_index
        self.alpha_cbow = alpha_cbow

    def profile(self, previous: str = "", following: str = "") -> HybridContextProfile:
        return HybridContextProfile(
            self.tfidf_index.profile(previous, following),
            self.cbow_index.profile(previous, following),
            alpha_cbow=self.alpha_cbow,
        )
