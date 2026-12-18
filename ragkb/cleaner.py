"""Очистка и нормализация текста документов"""
import unicodedata


def clean_text(raw):
    """Приводит текст к единому виду.

    Шаги:
    1. одинаковые символы(NFKC)
    2. Переносы строк — к \\n 
    3. Неразрывные пробелы и табуляции — к обычному пробелу.
    4. Внутри каждой строки несколько пробелов схлопываются в один.
    5. Пустые строки и строки из одних пробелов удаляются.
    """
    text = unicodedata.normalize("NFKC", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace(" ", " ").replace("\t", " ")

    lines = []
    for line in text.split("\n"): 
        line = " ".join(line.split())
        if line:
            lines.append(line)
    return "\n".join(lines)


def cleaning_stats(raw, cleaned):
    """Вывод информации в консоль после очистки"""
    return {
        "raw_chars": len(raw),
        "clean_chars": len(cleaned),
        "removed_chars": len(raw) - len(cleaned),
        "raw_lines": raw.count("\n") + 1,
        "clean_lines": len(cleaned.splitlines()),
    }
