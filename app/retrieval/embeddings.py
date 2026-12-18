import hashlib
import math
import re
from typing import Protocol

TOKEN_RE = re.compile(r"[a-z0-9_]+")

STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "is",
        "are",
        "for",
        "on",
        "with",
        "by",
        "as",
        "at",
        "from",
        "that",
        "this",
        "be",
        "it",
        "what",
        "how",
        "why",
        "when",
        "which",
    }
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


class EmbeddingProvider(Protocol):
    dim: int

    def embed(self, text: str) -> list[float]: ...


class DeterministicHashEmbedder:
    """
    L2-normalized signed feature-hashing dense embedder over unigrams and bigrams.
    Zero external model weights required; guarantees deterministic CI reproducibility.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        tokens = tokenize(text)
        vec = [0.0] * self.dim
        features: list[tuple[str, float]] = [(tok, 1.0) for tok in tokens]
        for i in range(len(tokens) - 1):
            features.append((f"{tokens[i]}_{tokens[i + 1]}", 1.35))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [v / norm for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} != {len(b)}")
    return sum(x * y for x, y in zip(a, b, strict=True))
