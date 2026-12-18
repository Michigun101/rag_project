"""Разбиение документов на фрагменты"""
import re

from .models import Chunk, Document

CHUNK_SIZE = 400
CHUNK_OVERLAP = 80

# Предложение заканчивается на . ! ? 
SENTENCE_RE = re.compile(r"(?<=[.!?])[\"'»)]*\s+")


def split_sentences(text):
    """Делит текст на предложения, сохраняя знак в конце каждого."""
    return [part.strip() for part in SENTENCE_RE.split(text) if part.strip()]


def force_split(text, max_chars):
    """Режет строку по словам, если она длиннее max_chars и по предложениям не делится"""
    pieces, current = [], ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            pieces.append(current)
        # одно слово длиннее лимита
        while len(word) > max_chars:
            pieces.append(word[:max_chars])
            word = word[max_chars:]
        current = word
    if current:
        pieces.append(current)
    return pieces


def document_units(text, max_chars):
    """Строки документа - каждая не длиннее max_chars."""
    units = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if len(line) <= max_chars:
            units.append(line)
            continue
        for sentence in split_sentences(line):
            if len(sentence) <= max_chars:
                units.append(sentence)
            else:
                units.extend(force_split(sentence, max_chars))
    return units


def overlap_tail(text, overlap, room):
    """Хвост предыдущего чанка не длиннее overlap и не больше room"""
    if overlap <= 0 or room <= 0:
        return ""
    tail = text[-min(overlap, len(text)):]
    space = tail.find(" ")
    if space != -1:
        tail = tail[space + 1:]
    if len(tail) > room:
        tail = tail[-room:]
        space = tail.find(" ")
        if space != -1:
            tail = tail[space + 1:]
    return tail.strip()


def join_parts(first, second):
    return f"{first}\n{second}" if first else second


def chunk_text(text, max_chars=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Делит очищенный текст на фрагменты"""
    if max_chars <= 0:
        raise ValueError("размер чанка должен быть больше нуля")
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap должен быть не меньше нуля и меньше размера чанка")

    unit_limit = max_chars - overlap - 1 if overlap else max_chars
    chunks, current = [], ""
    for unit in document_units(text, unit_limit):
        candidate = join_parts(current, unit)
        if len(candidate) <= max_chars or not current:
            current = candidate
            continue
        chunks.append(current)
        # новый чанк начинается с хвоста предыдущего, если для него осталось место
        tail = overlap_tail(current, overlap, room=max_chars - len(unit) - 1)
        candidate = join_parts(tail, unit)
        current = candidate if len(candidate) <= max_chars else unit
    if current:
        chunks.append(current)
    return chunks


def chunk_document(document, max_chars=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Один документ -> список Chunk"""
    texts = chunk_text(document.text, max_chars=max_chars, overlap=overlap)
    return [
        Chunk(
            document_id=document.doc_id,
            source_name=document.source.name,
            chunk_id=f"{document.doc_id}#{i}",
            index=i,
            text=part,
        )
        for i, part in enumerate(texts, 1)
    ]


def chunk_documents(documents, max_chars=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Все документы -> сплошной список фрагментов, в порядке документов."""
    chunks = []
    for document in documents:  
        chunks.extend(chunk_document(document, max_chars=max_chars, overlap=overlap))
    return chunks


def check_chunks(chunks, max_chars=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Самопроверка нарезки: длина, пустота и наличие перекрытия у соседей"""
    problems = []
    for chunk in chunks:
        if not chunk.text.strip():
            problems.append(f"{chunk.chunk_id}: пустой фрагмент")
        if chunk.chars > max_chars:
            problems.append(f"{chunk.chunk_id}: {chunk.chars} символов при лимите {max_chars}")
    by_doc = {}
    for chunk in chunks:
        by_doc.setdefault(chunk.document_id, []).append(chunk)
    for document_id, doc_chunks in by_doc.items():
        for previous, current in zip(doc_chunks, doc_chunks[1:]):
            if not overlap:
                continue
            # Хвост может быть короче overlap (граница слова)
            last_word = previous.text.split()[-1]
            head = current.text[:overlap + len(last_word) + 40]
            if last_word not in head:
                problems.append(f"{current.chunk_id}: нет перекрытия с {previous.chunk_id}")
    return problems
