"""Поиск по базе знаний из Weaviate"""
from dataclasses import dataclass
from math import sqrt

from .embeddings import Embedder
from .store import VectorStore

MODES = ("semantic", "hybrid")


class RetrievalError(Exception):
    """Ошибка поиска"""

@dataclass(frozen=True)
class Hit:
    """Один найденный фрагмент с оценкой близости"""

    chunk_id: str
    document_id: str
    source_name: str
    text: str
    distance: float | None      # для semantic - косинусное расстояние
    score: float | None         # для hybrid - итоговая оценка
    mode: str
    cosine: float | None = None

    @property
    def similarity(self):
        """semantic: 1 - расстояние, где 1 — почти совпадение, 0 — ничего общего."""
        if self.distance is not None:
            return round(1 - self.distance, 4)
        if self.cosine is not None:
            return round(self.cosine, 4)
        return None

    def preview(self, limit=160):
        """Первые строки текста в одну строку"""
        text = " ".join(self.text.split())
        return text if len(text) <= limit else text[:limit - 1] + "…"

def cosine_similarity(a, b):
    """Косинус между двумя векторами"""
    dot = sum(x * y for x, y in zip(a, b))
    norm = sqrt(sum(x * x for x in a)) * sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0

class Retriever:
    """Вопрос -> вектор запроса -> поиск в Weaviate -> список Hit"""

    def __init__(self, store=None, embedder=None):
        self.store = store or VectorStore()
        self.embedder = embedder or Embedder()

    def close(self):
        self.store.close()

    def search(self, query, top_k=5, mode="semantic", alpha=0.5):
        query = (query or "").strip()
        if not query:
            raise RetrievalError("пустой вопрос — искать нечего")
        if mode not in MODES:
            raise RetrievalError(f"неизвестный режим поиска {mode!r}; доступны: {', '.join(MODES)}")
        if top_k <= 0:
            raise RetrievalError("top-k должен быть больше нуля")

        collection = self.store.ensure_collection()
        vector = self.embedder.embed([query])[0]

        if mode == "semantic":
            result = collection.query.near_vector(
                near_vector=vector, limit=top_k, return_metadata=["distance"],
            )
        else:
            result = collection.query.hybrid(
                query=query, vector=vector, alpha=alpha, limit=top_k,
                return_metadata=["score"], include_vector=True,
            )

        hits = []
        for obj in result.objects:
            props = obj.properties
            cosine = None
            if mode == "hybrid":
                # У hybrid нет distance, поэтому считаем смысловую близость сами по векторам.
                stored = obj.vector.get("default", []) if isinstance(obj.vector, dict) else (obj.vector or [])
                cosine = cosine_similarity(vector, stored) if stored else None
            hits.append(Hit(
                chunk_id=props["chunk_id"],
                document_id=props["document_id"],
                source_name=props["source_name"],
                text=props["text"],
                distance=getattr(obj.metadata, "distance", None) if mode == "semantic" else None,
                score=getattr(obj.metadata, "score", None) if mode == "hybrid" else None,
                mode=mode,
                cosine=cosine,
            ))
        return hits
