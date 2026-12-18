import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from app.retrieval.embeddings import cosine_similarity


@dataclass(slots=True)
class CacheEntry:
    tenant_id: str
    query: str
    embedding: list[float]
    response_payload: dict
    expires_at: float


class SemanticCache:
    """
    Tenant-isolated semantic query cache matching cosine similarity >= threshold with TTL & LRU eviction.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.92,
        ttl_seconds: int = 300,
        max_entries: int = 512,
        now_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.now_fn = now_fn
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def _evict_expired(self, now: float) -> None:
        expired_keys = [k for k, v in self._entries.items() if v.expires_at <= now]
        for k in expired_keys:
            del self._entries[k]

    def get(self, tenant_id: str, query_embedding: list[float]) -> dict | None:
        now = self.now_fn()
        self._evict_expired(now)

        best_key: str | None = None
        best_sim = -1.0

        for key, entry in self._entries.items():
            if entry.tenant_id != tenant_id:
                continue
            sim = cosine_similarity(query_embedding, entry.embedding)
            if sim >= self.similarity_threshold and sim > best_sim:
                best_sim = sim
                best_key = key

        if best_key is None:
            self.misses += 1
            return None

        self.hits += 1
        self._entries.move_to_end(best_key)
        return self._entries[best_key].response_payload

    def set(
        self,
        tenant_id: str,
        query: str,
        query_embedding: list[float],
        response_payload: dict,
    ) -> None:
        now = self.now_fn()
        self._evict_expired(now)
        key = f"{tenant_id}:{query.strip().lower()}"
        if key in self._entries:
            del self._entries[key]
        while len(self._entries) >= self.max_entries:
            self._entries.popitem(last=False)
        self._entries[key] = CacheEntry(
            tenant_id=tenant_id,
            query=query,
            embedding=query_embedding,
            response_payload=response_payload,
            expires_at=now + self.ttl_seconds,
        )

    def clear(self) -> None:
        self._entries.clear()
