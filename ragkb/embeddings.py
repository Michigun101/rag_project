"""Векторы фрагментов - один запрос к API эмбеддингов на пачку текстов"""
import os

from openai import OpenAI

from .config import EMBEDDING_BATCH_SIZE, EMBEDDING_MODEL


class EmbeddingError(Exception):
    """Ошибка получения векторов (нет ключа, API ответил ошибкой, ответ неполный)"""


class Embedder:
    """Обёртка над эмбеддингами OpenAI-совместимого API"""

    def __init__(self, model=None, batch_size=EMBEDDING_BATCH_SIZE, timeout=60.0):
        if not os.environ.get("OPENAI_API_KEY"):
            raise EmbeddingError("не задана переменная OPENAI_API_KEY — без неё векторы не построить")
        self.model = model or EMBEDDING_MODEL
        self.batch_size = batch_size
        self.client = OpenAI(timeout=timeout, max_retries=2)
        self.dims = None

    def embed(self, texts):
        """Список текстов -> список векторов в том же порядке"""
        if not texts:
            return []
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            try:
                response = self.client.embeddings.create(model=self.model, input=batch)
            except Exception as e:  # сеть, ключ, лимиты — всё превращаем в понятный текст
                raise EmbeddingError(f"API эмбеддингов не ответил на пачку {start // self.batch_size + 1}: {e}") from e
            # API возвращает объекты с полем index; сортируем, чтобы порядок совпал с текстами.
            ordered = sorted(response.data, key=lambda item: item.index)
            if len(ordered) != len(batch):
                raise EmbeddingError(f"на пачку из {len(batch)} текстов пришло {len(ordered)} векторов")
            vectors.extend(item.embedding for item in ordered)
        self.dims = len(vectors[0])
        return vectors
