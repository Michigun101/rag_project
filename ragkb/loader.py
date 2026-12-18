"""Загрузка документов из папки базы знаний"""
from pathlib import Path

from .cleaner import clean_text
from .models import Document

SUPPORTED_EXTENSIONS = (".txt", ".md")


class KnowledgeBaseError(Exception):
    """Ошибка загрузки(папки нет, файлов нет, файл не читается)"""


def document_id(path):
    """Идентификатор документа"""
    return path.stem


def document_title(cleaned_text, path):
    """Заголовок документа"""
    for line in cleaned_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            return line.lstrip("#").strip()
        return line
    return path.stem


def read_document(path):
    """Читает один файл и сразу его очищает"""
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise KnowledgeBaseError(f"{path.name}: файл не в кодировке UTF-8 ({e})") from e
    except OSError as e:
        raise KnowledgeBaseError(f"{path.name}: не удалось прочитать файл ({e})") from e

    cleaned = clean_text(raw)
    if not cleaned:
        raise KnowledgeBaseError(f"{path.name}: после очистки текст пустой")
    return Document(
        doc_id=document_id(path),
        title=document_title(cleaned, path),
        source=path,
        raw_text=raw,
        text=cleaned,
    )


def load_documents(directory, extensions=SUPPORTED_EXTENSIONS):
    """Загружает все поддерживаемые файлы из папки, по алфавиту"""
    directory = Path(directory)
    if not directory.exists():
        raise KnowledgeBaseError(f"папка базы знаний не найдена: {directory}")
    if not directory.is_dir():
        raise KnowledgeBaseError(f"это не папка: {directory}")

    files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in extensions)
    if not files:
        raise KnowledgeBaseError(f"в папке {directory} нет файлов с расширениями {', '.join(extensions)}")

    return [read_document(path) for path in files]
