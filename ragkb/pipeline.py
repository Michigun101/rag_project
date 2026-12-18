"""Полный RAG-цикл: вопрос -> поиск фрагментов -> контекст -> ответ модели"""
from .config import MIN_SIMILARITY
from .generator import Generator
from .relevance import filter_hits
from .retriever import Retriever
from dataclasses import replace


class RagPipeline:
    """Связка Retriever + Generator - один вызов ask() проходит весь цикл RAG"""

    def __init__(self, retriever=None, generator=None):
        self.retriever = retriever or Retriever()
        self.generator = generator or Generator()

    def ask(self, question, top_k=5, mode="semantic", alpha=0.5, min_similarity=MIN_SIMILARITY):
        """Retrieval -> context -> LLM answer"""
        hits = self.retriever.search(question, top_k=top_k, mode=mode, alpha=alpha)
        relevant, weak = filter_hits(hits, min_similarity)
        if not relevant:
            return replace(self.generator.answer(question, []), weak_sources=weak)
        answer = self.generator.answer(question, relevant)
        return replace(answer, weak_sources=weak)

    def ask_without_retrieval(self, question):
        """Тот же вопрос без поиска — для сравнения с retrieval и без retrieval"""
        return self.generator.answer_without_context(question)

    def close(self):
        self.retriever.close()
