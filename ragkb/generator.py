"""Генерация ответа: retrieved -> prompt -> ответ со ссылками на источники"""
import os
import re
from dataclasses import dataclass

from openai import OpenAI

from .config import LLM_MODEL 

# Ответ, когда в контексте нет подходящих фактов или поиск ничего не нашёл
NO_ANSWER = "В предоставленном контексте нет информации, чтобы ответить на этот вопрос."

# Системный промпт - жёсткое ограничение на факты + обязательные ссылки на chunk_id
SYSTEM_PROMPT = """Ты — ассистент базы знаний сервиса «Северный Склад».
Отвечай на вопрос пользователя СТРОГО на основе фрагментов контекста ниже.

Правила:
1. Используй только факты из контекста. Не придумывай числа, сроки, цены, адреса, названия, телефоны и любые другие детали, которых нет в контексте. Знания вне контекста использовать запрещено.
2. Если в контексте нет ответа на вопрос, ответь ровно фразой: «{no_answer}»
3. После каждого факта указывай в квадратных скобках chunk_id фрагмента, откуда он взят, например [06_техподдержка#1]. Если факт подтверждается несколькими фрагментами, перечисли их подряд: [05_гарантия#1][05_гарантия#2].
4. Отвечай кратко, по-русски, без пересказа всего контекста.
""".strip()

# Промпт для ответа без поиска — базовая линия для сравнения с RAG
PLAIN_SYSTEM_PROMPT = """Ты — ассистент сервиса «Северный Склад». Ответь на вопрос пользователя кратко и по-русски,
используя свои общие знания. Если точного ответа не знаешь, скажи об этом."""

# Ссылка в ответе выглядит как [chunk_id#номер]
CITATION_RE = re.compile(r"\[([^\[\]\s]+#\d+)\]")


class GeneratorError(Exception):
    """Понятная ошибка генерации"""


@dataclass(frozen=True)
class Answer:
    """Ответ модели вместе с тем, на какие фрагменты он опирался"""

    question: str
    text: str
    model: str
    used_retrieval: bool
    sources: tuple          # Hit-и, переданные в контекст (пусто для ответа без поиска)
    cited: tuple            # chunk_id из sources, на которые модель сослалась в тексте
    weak_sources: tuple = ()  # фрагменты, отсеянные порогом релевантности

def build_context(hits):
    """Склеивает фрагменты в блок контекста"""
    blocks = [
        f"[{hit.chunk_id}] (источник: {hit.source_name})\n{hit.text}"
        for hit in hits
    ]
    return "\n\n".join(blocks)


def cited_sources(text, hits):
    """chunk_id из списка hits, которые модель упомянула в ответе"""
    known = {hit.chunk_id for hit in hits}
    seen = []
    for match in CITATION_RE.finditer(text):
        chunk_id = match.group(1)
        if chunk_id in known and chunk_id not in seen:
            seen.append(chunk_id)
    return tuple(seen)


class Generator:
    """Вызов chat-модели OpenAI-совместимого API"""

    def __init__(self, model=None, timeout=60.0, max_retries=3):
        if not os.environ.get("OPENAI_API_KEY"):
            raise GeneratorError("не задана переменная OPENAI_API_KEY — без неё модель не вызвать")
        self.model = model or LLM_MODEL
        self.client = OpenAI(timeout=timeout, max_retries=max_retries)

    def _chat(self, messages):
        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, temperature=0,
            )
        except Exception as e:  
            raise GeneratorError(f"LLM API не ответил: {e}") from e
        if not response.choices or not (response.choices[0].message.content or "").strip():
            raise GeneratorError("LLM API вернул пустой ответ")
        return response.choices[0].message.content.strip()

    def answer(self, question, hits):
        """Ответ только по найденным фрагментам"""
        question = (question or "").strip()
        if not question:
            raise GeneratorError("пустой вопрос")
        hits = tuple(hits)
        if not hits:
            return Answer(question, NO_ANSWER, self.model, True, (), ())
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.format(no_answer=NO_ANSWER)},
            {"role": "user", "content": f"Контекст:\n\n{build_context(hits)}\n\nВопрос: {question}"},
        ]
        text = self._chat(messages)
        return Answer(question, text, self.model, True, hits, cited_sources(text, hits))

    def answer_without_context(self, question):
        """Ответ без поиска"""
        question = (question or "").strip()
        if not question:
            raise GeneratorError("пустой вопрос")
        messages = [
            {"role": "system", "content": PLAIN_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        text = self._chat(messages)
        return Answer(question, text, self.model, False, (), ())
