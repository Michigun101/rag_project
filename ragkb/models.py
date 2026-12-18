"""Модель документа базы знаний."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    """Один загруженный документ"""

    doc_id: str          
    title: str           # заголовок
    source: Path         # путь к файлу
    raw_text: str        # сырой текст
    text: str            # текст после очистки

    @property
    def raw_chars(self):
        return len(self.raw_text)

    @property
    def chars(self):
        return len(self.text)

    @property
    def words(self):
        return len(self.text.split())

    @property
    def lines(self):
        return len(self.text.splitlines())

@dataclass(frozen=True)
class Chunk:
    """Фрагмент документа, готовый к поиску"""

    document_id: str
    source_name: str
    chunk_id: str
    index: int          # номер фрагмента в документе
    text: str

    @property
    def chars(self):
        return len(self.text)

    @property
    def words(self):
        return len(self.text.split())

