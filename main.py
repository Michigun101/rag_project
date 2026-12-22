"""RAG: загрузить документы базы знаний, очистить, нарезать на фрагменты"""
import argparse
import json
import sys
import time
from pathlib import Path

from ragkb.cleaner import cleaning_stats
from ragkb.chunker import CHUNK_OVERLAP, CHUNK_SIZE, check_chunks, chunk_documents
from ragkb.config import COLLECTION_NAME, EMBEDDING_MODEL, LLM_MODEL, MIN_SIMILARITY, WEAVIATE_URL
from ragkb.loader import KnowledgeBaseError, SUPPORTED_EXTENSIONS, load_documents

DEFAULT_DIR = Path(__file__).resolve().parent / "knowledge_base"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_DEMO = Path(__file__).resolve().parent / "demo" / "questions.json"


def print_table(documents):
    """Список загруженных документов"""
    width = max(len(d.source.name) for d in documents)
    print(f"{'#':>2}  {'файл':<{width}}  {'символов':>14}  {'строк':>9}  {'слов':>6}  заголовок")
    print("-" * (width + 60))
    for i, doc in enumerate(documents, 1):
        stats = cleaning_stats(doc.raw_text, doc.text)
        sizes = f"{stats['raw_chars']} → {stats['clean_chars']}"
        lines = f"{stats['raw_lines']} → {stats['clean_lines']}"
        title = doc.title if len(doc.title) <= 45 else doc.title[:42] + "..."
        print(f"{i:>2}  {doc.source.name:<{width}}  {sizes:>14}  {lines:>9}  {doc.words:>6}  {title}")


def print_totals(documents):
    raw_chars = sum(d.raw_chars for d in documents)
    clean_chars = sum(d.chars for d in documents)
    words = sum(d.words for d in documents)
    print("-" * 70)
    print(f"Всего документов: {len(documents)}")
    print(f"Символов до очистки: {raw_chars}, после: {clean_chars} (убрано {raw_chars - clean_chars})")
    print(f"Слов: {words}")
    print("База знаний загружена и очищена, документы готовы к следующему шагу — chunking.")


def print_chunks_summary(documents, chunks, max_chars, overlap):
    """Сводка по фрагментам"""
    per_doc = {}
    for chunk in chunks:
        per_doc.setdefault(chunk.document_id, []).append(chunk)

    width = max(len(d.doc_id) for d in documents)
    print(f"{'документ':<{width}}  {'чанков':>6}  {'символов':>10}  {'макс. длинa':>11}")
    print("-" * (width + 34))
    for doc in documents:
        doc_chunks = per_doc.get(doc.doc_id, [])
        sizes = sum(c.chars for c in doc_chunks)
        longest = max((c.chars for c in doc_chunks), default=0)
        print(f"{doc.doc_id:<{width}}  {len(doc_chunks):>6}  {sizes:>10}  {longest:>11}")

    problems = check_chunks(chunks, max_chars=max_chars, overlap=overlap)
    print("-" * (width + 34))
    print(f"Всего чанков: {len(chunks)} (размер {max_chars}, overlap {overlap})")
    print(f"Самопроверка нарезки: {'нарушений нет' if not problems else f'нарушений: {len(problems)}'}")
    for problem in problems[:10]:
        print(f"  - {problem}")


def import_stack():
    """Подключает Weaviate и эмбеддинги"""
    try:
        from ragkb.embeddings import Embedder, EmbeddingError
        from ragkb.store import StoreError, VectorStore
    except ImportError as e:
        raise SystemExit("Для --index, --verify и --reset нужны зависимости дня 3: "
                         "pip install -r requirements.txt") from e
    return Embedder, EmbeddingError, StoreError, VectorStore


def build_index(documents, args, Embedder, VectorStore):
    """Нарезка -> векторы -> загрузка в Weaviate"""
    chunks = chunk_documents(documents, max_chars=args.chunk_size, overlap=args.overlap)
    print(f"Фрагментов для загрузки: {len(chunks)}")
    print(f"Модель эмбеддингов: {EMBEDDING_MODEL}")

    started = time.time()
    embedder = Embedder(model=args.embedding_model)
    vectors = embedder.embed([chunk.text for chunk in chunks])
    print(f"Векторы: {len(vectors)}, размерность {embedder.dims}, за {time.time() - started:.1f} с")

    store = VectorStore(url=args.weaviate_url)
    try:
        loaded = store.upsert(chunks, vectors, embedding_model=embedder.model)
        total = store.count()
    finally:
        store.close()
    print(f"Загружено объектов: {loaded}")
    print(f"Всего в коллекции «{store.collection_name}»: {total} (Weaviate: {args.weaviate_url})")
    print("Повторный запуск --index не создаст дублей: UUID считается из chunk_id.")


def verify_index(args, VectorStore):
    """Проверка, что объекты, метаданные и векторы в базе"""
    store = VectorStore(url=args.weaviate_url)
    try:
        total = store.count()
        print(f"Коллекция «{store.collection_name}»: объектов {total}")
        for number, item in enumerate(store.sample(3), 1):
            props = item["properties"]
            print(f"\n  {number}. uuid: {item['uuid']}")
            print(f"     chunk_id: {props.get('chunk_id')}   document_id: {props.get('document_id')}")
            print(f"     source_name: {props.get('source_name')}   слов: {len(str(props.get('text', '')).split())}")
            print(f"     размерность вектора: {item['vector_dims']}   модель: {props.get('embedding_model')}")
        if total == 0:
            print("База пуста: запустите python main.py --index")
    finally:
        store.close()


def import_retriever():
    """Подключает поиск"""
    from ragkb.retriever import RetrievalError, Retriever
    return Retriever, RetrievalError


def print_hits(query, hits):
    """Найденные фрагменты"""
    print(f"\nВопрос: {query}")
    if not hits:
        print("  Ничего не найдено.")
        return
    print(f"  Найдено фрагментов: {len(hits)}\n")
    for rank, hit in enumerate(hits, 1):
        if hit.mode == "semantic":
            metric = f"расстояние {hit.distance:.3f}  близость {hit.similarity:.3f}"
        else:
            metric = f"score {hit.score:.3f}"
        print(f"  {rank}. [{metric}]")
        print(f"     chunk_id: {hit.chunk_id}   source: {hit.source_name}")
        print(f"     {hit.preview()}\n")


def load_questions(path):
    """Тестовые вопросы"""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Файл с вопросами не найден: {path}")
    try:
        questions = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SystemExit(f"{path}: файл не является корректным JSON ({e})")
    if not isinstance(questions, list) or not questions:
        raise SystemExit(f"{path}: ожидался непустой список вопросов")
    return questions


def evaluate(retriever, args):
    """Прогоняет вопросы из файла и смотрит, нашёлся ли ожидаемый документ в top-k"""
    questions = load_questions(args.questions)
    print(f"Тестовых вопросов: {len(questions)}. Режим: {args.mode}"
          + (f", alpha={args.alpha}" if args.mode == "hybrid" else "") + f". top-k: {args.top_k}\n")

    hits_at_k = 0
    hits_at_1 = 0
    rows = []
    for number, item in enumerate(questions, 1):
        question = item["question"]
        expected = item["expected_document"]
        found = retriever.search(question, top_k=args.top_k, mode=args.mode, alpha=args.alpha)
        rank = next((i for i, hit in enumerate(found, 1) if hit.document_id == expected), None)
        top1 = found[0].document_id if found else "—"
        hits_at_k += rank is not None
        hits_at_1 += rank == 1
        rows.append((number, question, expected, rank, top1))

    width = max(len(r[1]) for r in rows)
    print(f"{'#':>2}  {'вопрос':<{width}}  {'ожидался':<26}  {'место':>5}  top-1")
    print("-" * (width + 50))
    for number, question, expected, rank, top1 in rows:
        place = f"{rank}" if rank else "—"
        mark = "ok" if rank == 1 else ("найден" if rank else "MISS")
        print(f"{number:>2}  {question:<{width}}  {expected:<26}  {place:>5}  {top1}  [{mark}]")
    print("-" * (width + 50))
    print(f"Попадание ожидаемого документа в top-{args.top_k}: {hits_at_k} из {len(rows)}")
    print(f"Ожидаемый документ на первом месте: {hits_at_1} из {len(rows)}")
    return hits_at_k, len(rows)



def import_generator():
    """Подключает генерацию ответа"""
    from ragkb.generator import Generator, GeneratorError
    return Generator, GeneratorError


def import_pipeline():
    """Подключает полный RAG-цикл"""
    from ragkb.pipeline import RagPipeline
    return RagPipeline


def hit_metric(hit):
    """Оценка фрагмента для печати"""
    if hit.mode == "semantic":
        return f"близость {hit.similarity:.3f}"
    return f"score {hit.score:.3f}"


def print_sources(answer):
    """Источники, переданные в контекст, и ссылки, которые модель поставила в ответе"""
    if answer.sources:
        print("\nИсточники, переданные в контекст:")
        for i, hit in enumerate(answer.sources, 1):
            print(f"  {i}. [{hit.chunk_id}]  {hit.source_name}  ({hit_metric(hit)})")
    elif getattr(answer, "weak_sources", ()):
        best = max(answer.weak_sources, key=lambda h: h.similarity or 0)
        print(f"\nКонтекст отклонён порогом релевантности: лучший фрагмент "
              f"[{best.chunk_id}] имеет близость {best.similarity:.3f} — ниже порога. Модель не вызывалась.")
    if getattr(answer, "weak_sources", ()):
        dropped = ", ".join(f"[{h.chunk_id}] {h.similarity:.3f}" for h in answer.weak_sources)
        print(f"Отсеяно порогом (шум): {dropped}")
    cited = ", ".join(f"[{c}]" for c in answer.cited)
    print("Ссылки в ответе: " + (cited if cited else "нет (модель не указала chunk_id)"))


def print_answer(answer):
    """Ответ модели целиком"""
    kind = "с поиском (RAG)" if answer.used_retrieval else "без поиска (только знания модели)"
    print(f"\nВопрос: {answer.question}")
    print(f"Режим: {kind}. Модель: {answer.model}")
    print(f"\nОтвет:\n  {answer.text}")
    if answer.used_retrieval:
        print_sources(answer)


def print_comparison(pipeline, args):
    """Один вопрос дважды - без поиска и по найденному контексту"""
    plain = pipeline.ask_without_retrieval(args.compare)
    rag = pipeline.ask(args.compare, top_k=args.top_k, mode=args.mode, alpha=args.alpha,
                       min_similarity=args.min_similarity)
    print(f"\n{'=' * 70}\nВопрос: {args.compare}\n{'=' * 70}")
    print(f"\n--- Без retrieval (модель отвечает по своим знаниям) ---\n  {plain.text}")
    print(f"\n--- С retrieval ({args.mode}, top-k={args.top_k}) ---\n  {rag.text}")
    print_sources(rag)


def run_rag_eval(pipeline, args):
    """Полный цикл RAG на всех тестовых вопросах"""
    from ragkb.generator import NO_ANSWER
    questions = load_questions(args.questions)
    print(f"Тестовых вопросов: {len(questions)}. Режим: {args.mode}"
          + (f", alpha={args.alpha}" if args.mode == "hybrid" else "") + f". top-k: {args.top_k}\n")
    results = []
    context_hits = 0
    cited_answers = 0
    no_answer = 0
    for number, item in enumerate(questions, 1):
        question = item["question"]
        expected = item["expected_document"]
        answer = pipeline.ask(question, top_k=args.top_k, mode=args.mode, alpha=args.alpha,
                              min_similarity=args.min_similarity)
        in_context = any(hit.document_id == expected for hit in answer.sources)
        has_citation = bool(answer.cited)
        refused = answer.text.strip() == NO_ANSWER
        context_hits += in_context
        cited_answers += has_citation
        no_answer += refused
        results.append({
            "question": question,
            "expected_document": expected,
            "answer": answer.text,
            "cited": list(answer.cited),
            "expected_in_context": in_context,
            "refused": refused,
            "weak_sources": [h.chunk_id for h in answer.weak_sources],
            "sources": [
                {"chunk_id": h.chunk_id, "document_id": h.document_id, "source_name": h.source_name,
                 "similarity": h.similarity, "score": h.score}
                for h in answer.sources
            ],
            "model": answer.model,
        })
        print("=" * 70)
        print(f"{number}. {question}")
        print(f"   Ответ: {answer.text}")
        print(f"   Источники в контексте: {', '.join(h.chunk_id for h in answer.sources) or '—'}")
        print(f"   Ссылки в ответе: {', '.join(answer.cited) or 'нет'}")
    print("=" * 70)
    print(f"Ожидаемый документ попал в контекст: {context_hits} из {len(results)}")
    print(f"Ответ содержит ссылку на источник: {cited_answers} из {len(results)}")
    print(f"Модель ответила «нет информации»: {no_answer} из {len(results)}")
    out = RESULTS_DIR / "rag_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "model": pipeline.generator.model, "top_k": args.top_k, "mode": args.mode,
        "alpha": args.alpha, "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Результаты сохранены в {out}")


def run_quality(pipeline, args):
    """качество retrieval на хороших и плохих вопросах"""
    from ragkb.generator import NO_ANSWER
    from ragkb.relevance import filter_hits
    good = load_questions(args.questions)
    bad = load_questions(args.unanswerable)
    threshold = args.min_similarity

    print(f"Порог близости: {threshold}. Режим: {args.mode}"
          + (f", alpha={args.alpha}" if args.mode == "hybrid" else "") + f". top-k: {args.top_k}\n")

    print("Хорошие вопросы (база знаний отвечает):")
    rows = []
    for number, item in enumerate(good, 1):
        hits = pipeline.retriever.search(item["question"], top_k=args.top_k, mode=args.mode, alpha=args.alpha)
        relevant, weak = filter_hits(hits, threshold)
        top1_sim = hits[0].similarity if hits else 0.0
        top1_ok = bool(hits) and hits[0].document_id == item["expected_document"]
        in_context = any(h.document_id == item["expected_document"] for h in relevant)
        rows.append((number, item["question"], top1_sim, len(relevant), len(weak), top1_ok, in_context))
    width = max(len(r[1]) for r in rows)
    print(f"{'#':>2}  {'вопрос':<{width}}  {'top-1':>6}  {'релев.':>6}  {'шум':>4}  итог")
    print("-" * (width + 42))
    for number, question, top1_sim, kept, noise, top1_ok, in_context in rows:
        mark = "ok" if top1_ok and in_context else ("в контексте" if in_context else "MISS")
        print(f"{number:>2}  {question:<{width}}  {top1_sim:>6.3f}  {kept:>3}/{args.top_k:<2}  {noise:>4}  {mark}")
    total_chunks = len(rows) * args.top_k
    noise_total = sum(r[4] for r in rows)
    print("-" * (width + 42))
    print(f"Ожидаемый документ на первом месте: {sum(r[5] for r in rows)} из {len(rows)}")
    print(f"Ожидаемый документ в контексте после порога: {sum(r[6] for r in rows)} из {len(rows)}")
    print(f"Шум отсеян порогом: {noise_total} из {total_chunks} фрагментов "
          f"(в среднем {noise_total / len(rows):.1f} на вопрос)")
    print(f"Средняя близость top-1: {sum(r[2] for r in rows) / len(rows):.3f}\n")

    print("Плохие вопросы (в базе знаний ответа нет):")
    bad_rows = []
    for number, item in enumerate(bad, 1):
        question = item["question"]
        hits = pipeline.retriever.search(question, top_k=args.top_k, mode=args.mode, alpha=args.alpha)
        relevant, weak = filter_hits(hits, threshold)
        top1_sim = hits[0].similarity if hits else 0.0
        if not relevant:
            bad_rows.append((number, question, top1_sim, "отклонён порогом", "—", True))
            continue
        answer = pipeline.generator.answer(question, relevant)
        refused = answer.text.strip() == NO_ANSWER
        bad_rows.append((number, question, top1_sim, "прошёл порог", "отказ" if refused else "ОТВЕТ", refused))
    width = max(len(r[1]) for r in bad_rows)
    print(f"{'#':>2}  {'вопрос':<{width}}  {'top-1':>6}  {'контекст':<16}  итог")
    print("-" * (width + 42))
    for number, question, top1_sim, gate, llm, ok in bad_rows:
        print(f"{number:>2}  {question:<{width}}  {top1_sim:>6.3f}  {gate:<16}  "
              f"{'[ok]' if ok else '[FAIL: ' + llm + ']'}")
    print("-" * (width + 42))
    gate_rejected = sum(1 for r in bad_rows if r[3] == "отклонён порогом")
    llm_refused = sum(1 for r in bad_rows if r[3] == "прошёл порог" and r[5])
    honest = sum(1 for r in bad_rows if r[5])
    print(f"Отклонено порогом: {gate_rejected} из {len(bad_rows)}")
    print(f"Отказ модели на оставшихся: {llm_refused} из {len(bad_rows) - gate_rejected}")
    print(f"Честный отказ (без выдумки): {honest} из {len(bad_rows)}")
    out = RESULTS_DIR / "quality.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "threshold": threshold, "mode": args.mode, "alpha": args.alpha, "top_k": args.top_k,
        "good": [
            {"question": r[1], "top1_similarity": round(r[2], 4), "relevant": r[3], "noise": r[4],
             "top1_expected": r[5], "expected_in_context": r[6]}
            for r in rows
        ],
        "bad": [
            {"question": r[1], "top1_similarity": round(r[2], 4), "gate": r[3], "llm": r[4], "honest": r[5]}
            for r in bad_rows
        ],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Результаты сохранены в {out}")


def run_demo(pipeline, args):
    """demo-вопросы через полный RAG-цикл"""
    from ragkb.generator import NO_ANSWER
    questions = load_questions(args.demo_questions)
    print(f"Demo-вопросов: {len(questions)}. Модель: {pipeline.generator.model}. "
          f"Режим: {args.mode}" + (f", alpha={args.alpha}" if args.mode == "hybrid" else "")
          + f". top-k: {args.top_k}. Порог близости: {args.min_similarity}\n")
    results = []
    ok_count = 0
    for number, item in enumerate(questions, 1):
        question = item["question"]
        expected = item.get("expected_document")
        answer = pipeline.ask(question, top_k=args.top_k, mode=args.mode, alpha=args.alpha,
                              min_similarity=args.min_similarity)
        refused = answer.text.strip() == NO_ANSWER
        if expected is None:
            ok = refused
            verdict = "честный отказ" if ok else "FAIL: ожидался отказ"
        else:
            ok = any(h.document_id == expected for h in answer.sources) and bool(answer.cited) and not refused
            verdict = "ok" if ok else "FAIL"
        ok_count += ok
        print("=" * 70)
        print(f"{number}. {question}")
        print(f"\nОтвет:\n  {answer.text}")
        if answer.sources:
            print("\nКонтекст (фрагменты, переданные модели):")
            for i, hit in enumerate(answer.sources, 1):
                print(f"  [{i}] {hit.chunk_id} · {hit.source_name} · {hit_metric(hit)}")
                print(f"      {hit.preview(120)}")
        if answer.weak_sources:
            dropped = ", ".join(f"[{h.chunk_id}] {h.similarity:.3f}" for h in answer.weak_sources)
            print(f"\nОтсеяно порогом (шум): {dropped}")
        cited = ", ".join(f"[{c}]" for c in answer.cited)
        print(f"Ссылки в ответе: {cited if cited else 'нет'}")
        print(f"Проверка: {verdict}")
        results.append({
            "question": question,
            "expected_document": expected,
            "answer": answer.text,
            "cited": list(answer.cited),
            "verdict": verdict,
            "sources": [
                {"chunk_id": h.chunk_id, "source_name": h.source_name, "document_id": h.document_id,
                 "similarity": h.similarity, "score": h.score, "text": h.text}
                for h in answer.sources
            ],
            "weak_sources": [h.chunk_id for h in answer.weak_sources],
            "model": answer.model,
        })
    print("=" * 70)
    print(f"Demo пройдено: {ok_count} из {len(results)}")
    out = RESULTS_DIR / "demo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "model": pipeline.generator.model, "top_k": args.top_k, "mode": args.mode,
        "alpha": args.alpha, "min_similarity": args.min_similarity, "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Результаты сохранены в {out}")


def print_chunks_of_document(document, chunks):
    """Несколько фрагментов документа с метаданными"""
    print(f"Документ {document.doc_id} — «{document.title}»")
    print(f"Чанков: {len(chunks)}\n")
    for chunk in chunks:
        print("=" * 70)
        print(f"chunk_id: {chunk.chunk_id}   document_id: {chunk.document_id}   "
              f"source_name: {chunk.source_name}")
        print(f"номер: {chunk.index}   символов: {chunk.chars}   слов: {chunk.words}")
        print("-" * 70)
        print(chunk.text)
        print()


def find_by_prefix(documents, prefix):
    """Ищет документ по началу имени файла"""
    matches = [d for d in documents if d.doc_id.startswith(prefix) or d.source.name.startswith(prefix)]
    if not matches:
        raise SystemExit(f"Документ с началом «{prefix}» не найден. Доступны: "
                         + ", ".join(d.doc_id for d in documents))
    if len(matches) > 1:
        raise SystemExit(f"Под «{prefix}» подходит несколько документов: "
                         + ", ".join(d.doc_id for d in matches))
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description="Загрузка и очистка базы знаний")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="папка с документами")
    parser.add_argument("--ext", nargs="+", default=list(SUPPORTED_EXTENSIONS),
                        help="расширения файлов (по умолчанию .txt и .md)")
    parser.add_argument("--show", help="напечатать очищенный текст документа по началу имени файла")
    parser.add_argument("--chunks", action="store_true", help="показать нарезку: сколько фрагментов в каждом документе")
    parser.add_argument("--show-chunks", help="напечатать фрагменты документа с метаданными")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help=f"размер чанка в символах (по умолчанию {CHUNK_SIZE})")
    parser.add_argument("--overlap", type=int, default=CHUNK_OVERLAP, help=f"перекрытие в символах (по умолчанию {CHUNK_OVERLAP})")
    parser.add_argument("--index", action="store_true", help="нарезать, построить векторы и загрузить в Weaviate")
    parser.add_argument("--verify", action="store_true", help="проверить объекты в Weaviate")
    parser.add_argument("--reset", action="store_true", help="удалить коллекцию в Weaviate перед загрузкой")
    parser.add_argument("--weaviate-url", default=WEAVIATE_URL, help=f"адрес Weaviate (по умолчанию {WEAVIATE_URL})")
    parser.add_argument("--embedding-model", help=f"модель эмбеддингов (по умолчанию {EMBEDDING_MODEL})")
    parser.add_argument("--search", help="найти фрагменты по вопросу")
    parser.add_argument("--top-k", type=int, default=5, help="сколько фрагментов вернуть (по умолчанию 5)")
    parser.add_argument("--mode", default="semantic", choices=["semantic", "hybrid"], help="режим поиска")
    parser.add_argument("--alpha", type=float, default=0.5, help="для hybrid: доля смысла, 0 — только слова, 1 — только смысл")
    parser.add_argument("--evaluate", action="store_true", help="прогнать тестовые вопросы")
    parser.add_argument("--questions", default=str(Path(__file__).resolve().parent / "eval" / "questions.json"),
                        help="файл с тестовыми вопросами")
    parser.add_argument("--ask", help="полный RAG-цикл: ответ по найденному контексту с источниками")
    parser.add_argument("--no-retrieval", action="store_true", help="с --ask: ответить без поиска (только знания модели)")
    parser.add_argument("--compare", help="ответить на вопрос с retrieval и без, показать рядом")
    parser.add_argument("--rag-eval", action="store_true", help="прогнать тестовые вопросы через полный RAG-цикл")
    parser.add_argument("--llm-model", help=f"модель для генерации ответа (по умолчанию {LLM_MODEL})")
    parser.add_argument("--min-similarity", type=float, default=MIN_SIMILARITY,
                        help=f"порог близости фрагмента: ниже — слабый контекст (по умолчанию {MIN_SIMILARITY})")
    parser.add_argument("--quality", action="store_true", help="оценка качества retrieval и отказов на плохих вопросах")
    parser.add_argument("--unanswerable", default=str(Path(__file__).resolve().parent / "eval" / "unanswerable.json"),
                        help="файл с вопросами, на которые база знаний отвечать не должна")
    parser.add_argument("--demo", action="store_true", help="demo-вопросы: ответы, контекст и источники")
    parser.add_argument("--demo-questions", default=str(DEFAULT_DEMO), help="файл с demo-вопросами")
    args = parser.parse_args()

    try:
        documents = load_documents(args.dir, extensions=tuple(e.lower() for e in args.ext))
    except KnowledgeBaseError as e:
        raise SystemExit(f"Ошибка загрузки: {e}")

    print(f"База знаний: {Path(args.dir).resolve()}")
    print(f"Найдено документов: {len(documents)} (расширения: {', '.join(args.ext)})\n")

    if args.ask or args.compare or args.rag_eval or args.quality or args.demo:
        Embedder, EmbeddingError, StoreError, VectorStore = import_stack()
        Retriever, RetrievalError = import_retriever()
        Generator, GeneratorError = import_generator()
        RagPipeline = import_pipeline()
        try:
            generator = Generator(model=args.llm_model)
            if args.ask and args.no_retrieval and not (args.compare or args.rag_eval or args.quality or args.demo):
                print_answer(generator.answer_without_context(args.ask))
            else:
                retriever = Retriever(store=VectorStore(url=args.weaviate_url), embedder=Embedder(model=args.embedding_model))
                pipeline = RagPipeline(retriever=retriever, generator=generator)
                try:
                    if args.ask and not args.no_retrieval:
                        print_answer(pipeline.ask(args.ask, top_k=args.top_k, mode=args.mode,
                                                  alpha=args.alpha, min_similarity=args.min_similarity))
                    if args.compare:
                        print_comparison(pipeline, args)
                    if args.rag_eval:
                        run_rag_eval(pipeline, args)
                    if args.quality:
                        run_quality(pipeline, args)
                    if args.demo:
                        run_demo(pipeline, args)
                finally:
                    pipeline.close()
        except (StoreError, EmbeddingError, RetrievalError, GeneratorError) as e:
            raise SystemExit(f"Ошибка: {e}")
        return 0

    if args.search or args.evaluate:
        Embedder, EmbeddingError, StoreError, VectorStore = import_stack()
        Retriever, RetrievalError = import_retriever()
        try:
            retriever = Retriever(store=VectorStore(url=args.weaviate_url), embedder=Embedder(model=args.embedding_model))
            try:
                if args.search:
                    print_hits(args.search, retriever.search(args.search, top_k=args.top_k, mode=args.mode, alpha=args.alpha))
                if args.evaluate:
                    evaluate(retriever, args)
            finally:
                retriever.close()
        except (StoreError, EmbeddingError, RetrievalError) as e:
            raise SystemExit(f"Ошибка: {e}")
        return 0

    if args.index or args.verify or args.reset:
        Embedder, EmbeddingError, StoreError, VectorStore = import_stack()
        try:
            if args.reset:
                store = VectorStore(url=args.weaviate_url)
                try:
                    print("Коллекция удалена" if store.reset() else "Коллекции не было — удалять нечего")
                finally:
                    store.close()
            if args.index:
                build_index(documents, args, Embedder, VectorStore)
            if args.verify:
                verify_index(args, VectorStore)
        except (StoreError, EmbeddingError) as e:
            raise SystemExit(f"Ошибка: {e}")
        return 0

    if args.show:
        doc = find_by_prefix(documents, args.show)
        print(f"Документ {doc.doc_id} — «{doc.title}»\n")
        print(doc.text)
        return 0

    chunks = None
    if args.chunks or args.show_chunks:
        try:
            chunks = chunk_documents(documents, max_chars=args.chunk_size, overlap=args.overlap)
        except ValueError as e:
            raise SystemExit(f"Ошибка нарезки: {e}")

    if args.show_chunks:
        doc = find_by_prefix(documents, args.show_chunks)
        print_chunks_of_document(doc, [c for c in chunks if c.document_id == doc.doc_id])
        return 0

    if args.chunks:
        print_chunks_summary(documents, chunks, args.chunk_size, args.overlap)
        return 0

    print_table(documents)
    print()
    print_totals(documents)
    return 0


if __name__ == "__main__":
    sys.exit(main())
