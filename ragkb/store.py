"""Хранилище фрагментов в Weaviate: схема, загрузка, проверка."""
import weaviate
from weaviate.classes.config import Configure, DataType, Property
from weaviate.classes.data import DataObject
from weaviate.util import generate_uuid5

from .config import COLLECTION_NAME, WEAVIATE_URL, weaviate_parts

# Свойства объекта в Weaviate
PROPERTIES = [
    Property(name="document_id", data_type=DataType.TEXT, description="Идентификатор документа"),
    Property(name="source_name", data_type=DataType.TEXT, description="Имя файла источника"),
    Property(name="chunk_id", data_type=DataType.TEXT, description="Идентификатор фрагмента"),
    Property(name="text", data_type=DataType.TEXT, description="Текст фрагмента"),
    Property(name="chunk_index", data_type=DataType.INT, description="Номер фрагмента в документе"),
    Property(name="chars", data_type=DataType.INT, description="Длина фрагмента в символах"),
    Property(name="embedding_model", data_type=DataType.TEXT, description="Какой моделью построен вектор"),
]


class StoreError(Exception):
    """Ошибка работы с Weaviate"""


class VectorStore:
    """Подключение к Weaviate и операции с коллекцией фрагментов"""

    def __init__(self, url=WEAVIATE_URL, collection_name=COLLECTION_NAME):
        self.collection_name = collection_name
        try:
            self.client = weaviate.connect_to_custom(**weaviate_parts(url))
        except Exception as e:
            raise StoreError(
                f"не удалось подключиться к Weaviate по адресу {url}: {e}. "
                "Проверьте, что сервер запущен (docker compose up -d) и адрес в WEAVIATE_URL"
            ) from e

    def close(self):
        self.client.close()

    def ensure_collection(self):
        """Создаёт коллекцию, если её нет"""
        if not self.client.collections.exists(self.collection_name):
            self.client.collections.create(
                name=self.collection_name,
                vector_config=Configure.Vectors.self_provided(),
                properties=PROPERTIES,
            )
        return self.client.collections.get(self.collection_name)

    def reset(self):
        """Удаляет коллекцию целиком"""
        if self.client.collections.exists(self.collection_name):
            self.client.collections.delete(self.collection_name)
            return True
        return False

    def upsert(self, chunks, vectors, embedding_model):
        """Загружает фрагменты с векторами"""
        if len(chunks) != len(vectors):
            raise StoreError(f"фрагментов {len(chunks)}, векторов {len(vectors)} — данные рассинхронизированы")
        collection = self.ensure_collection()
        objects = [
            DataObject(
                uuid=generate_uuid5(chunk.chunk_id),
                vector=vector,
                properties={
                    "document_id": chunk.document_id,
                    "source_name": chunk.source_name,
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "chunk_index": chunk.index,
                    "chars": chunk.chars,
                    "embedding_model": embedding_model,
                },
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        result = collection.data.insert_many(objects)
        if result.errors:
            details = "; ".join(f"{uid}: {err.message}" for uid, err in list(result.errors.items())[:3])
            raise StoreError(f"не загружено объектов: {len(result.errors)}; примеры: {details}")
        return len(objects)

    def count(self):
        collection = self.client.collections.get(self.collection_name)
        return collection.aggregate.over_all(total_count=True).total_count

    def sample(self, limit=3):
        """Несколько объектов с вектором для проверки, что метаданные и векторы на месте"""
        collection = self.client.collections.get(self.collection_name)
        objects = collection.query.fetch_objects(limit=limit, include_vector=True).objects
        return [
            {
                "uuid": str(obj.uuid),
                "properties": obj.properties,
                "vector_dims": len(obj.vector.get("default", [])) if isinstance(obj.vector, dict) else 0,
            }
            for obj in objects
        ]
