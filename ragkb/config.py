"""Настройки подключения и модели"""
import os
from urllib.parse import urlparse

# По умолчанию — локальный запуск Weaviate
WEAVIATE_URL = os.environ.get("WEAVIATE_URL", "http://127.0.0.1:8080")

# Имя коллекции 
COLLECTION_NAME = os.environ.get("WEAVIATE_COLLECTION", "KnowledgeChunk")

# Модель эмбеддингов и размер пачки запросов к API
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_BATCH_SIZE = int(os.environ.get("EMBEDDING_BATCH_SIZE", "64"))

# Модель для генерации ответа на основе найденного контекста
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

# Порог близости фрагмента
MIN_SIMILARITY = float(os.environ.get("RAG_MIN_SIMILARITY", "0.45"))


def weaviate_parts(url=WEAVIATE_URL):
    """Разбирает адрес вида на части для подключения клиента"""
    parsed = urlparse(url if "://" in url else f"http://{url}")
    if not parsed.hostname:
        raise ValueError(f"не удалось разобрать адрес Weaviate: {url!r}")
    host = parsed.hostname
    return {
        "http_host": host,
        "http_port": parsed.port or (443 if parsed.scheme == "https" else 8080),
        "http_secure": parsed.scheme == "https",
        "grpc_host": host,
        "grpc_port": int(os.environ.get("WEAVIATE_GRPC_PORT", "50051")),
        "grpc_secure": parsed.scheme == "https",
    }
