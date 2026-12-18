"""Пакет RAG-пайплайна. День 1: загрузка и очистка документов.

Модули:
    models  — модели документа и фрагмента (`Document`, `Chunk`);
    cleaner — очистка и нормализация текста;
    loader  — чтение файлов из папки базы знаний;
    chunker — разбиение документов на фрагменты;
    embeddings — векторы фрагментов через API эмбеддингов;
    store — загрузка фрагментов в Weaviate.

Модули embeddings и store требуют сторонних библиотек, поэтому здесь они не импортируются:
их подключают напрямую (from ragkb.store import VectorStore), когда они действительно нужны.
Дальше по плану: retriever, generator.
"""
from .chunker import chunk_document, chunk_documents
from .loader import load_documents
from .models import Chunk, Document

__all__ = ["Chunk", "Document", "chunk_document", "chunk_documents", "load_documents"]
