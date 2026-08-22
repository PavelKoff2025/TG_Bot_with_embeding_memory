from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv(Path(__file__).resolve().parent / ".env")


class PineconeClient:
    """Клиент для подключения к Pinecone и работы с векторами.

    Поддерживает запись (upsert), чтение по id (fetch), поиск ближайших
    соседей (query) и удаление векторов.
    """

    def __init__(
        self,
        api_key: str | None = None,
        index_name: str | None = None,
        namespace: str = "",
    ) -> None:
        """Создаёт клиент и подключается к индексу Pinecone.

        Args:
            api_key: API-ключ Pinecone. Если не задан, берётся из
                переменных окружения ``PINECONE_API_KEY`` или
                ``PENICONE_API_KEY``.
            index_name: Имя индекса. Если не задано, берётся из
                ``PINECONE_INDEX_NAME``.
            namespace: Пространство имён по умолчанию для операций.
                Пустая строка — namespace по умолчанию в Pinecone.

        Raises:
            ValueError: Если не удалось определить ключ или имя индекса.
        """
        self.api_key = (
            api_key
            or os.getenv("PINECONE_API_KEY")
            or os.getenv("PENICONE_API_KEY")
        )
        self.index_name = index_name or os.getenv("PINECONE_INDEX_NAME")
        self.namespace = namespace
        self._pc: Pinecone | None = None
        self._index = None

        if not self.api_key:
            raise ValueError(
                "Не задан API-ключ Pinecone. Передайте api_key или "
                "установите PINECONE_API_KEY в .env"
            )
        if not self.index_name:
            raise ValueError(
                "Не задано имя индекса. Передайте index_name или "
                "установите PINECONE_INDEX_NAME в .env"
            )

        self.connect()

    def connect(self) -> Any:
        """Подключается к Pinecone и открывает указанный индекс.

        Returns:
            Объект индекса Pinecone (``pinecone.Index``), готовый
            к операциям с векторами.
        """
        self._pc = Pinecone(api_key=self.api_key)
        self._index = self._pc.Index(self.index_name)
        return self._index

    @property
    def index(self) -> Any:
        """Возвращает активный индекс, при необходимости переподключаясь.

        Returns:
            Объект индекса Pinecone.
        """
        if self._index is None:
            self.connect()
        return self._index

    def _ns(self, namespace: str | None) -> str:
        return self.namespace if namespace is None else namespace

    def upsert(
        self,
        vectors: list[dict[str, Any]],
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Записывает векторы в индекс (вставляет или перезаписывает).

        Args:
            vectors: Список словарей вида::

                {
                    "id": "vec-1",
                    "values": [0.1, 0.2, ...],
                    "metadata": {"title": "Пицца"}  # необязательно
                }

                ``id`` — уникальный идентификатор вектора (str).
                ``values`` — эмбеддинг (list[float]), длина должна
                совпадать с dimension индекса.
                ``metadata`` — произвольные поля для фильтрации.
            namespace: Namespace для записи. Если ``None``, используется
                значение, заданное при создании клиента.

        Returns:
            Словарь с ключом ``upserted_count`` — число записанных векторов.
        """
        response = self.index.upsert(
            vectors=vectors,
            namespace=self._ns(namespace),
            timeout=120,
        )
        return {"upserted_count": getattr(response, "upserted_count", None)}

    def fetch(
        self,
        ids: list[str],
        namespace: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Читает векторы из индекса по списку идентификаторов.

        Args:
            ids: Список id векторов, которые нужно получить.
            namespace: Namespace для чтения. Если ``None``, используется
                значение, заданное при создании клиента.

        Returns:
            Словарь ``{id: {"id", "values", "metadata"}}``.
            Отсутствующие id в ответ не попадают.
        """
        response = self.index.fetch(
            ids=ids,
            namespace=self._ns(namespace),
        )
        vectors = getattr(response, "vectors", None) or {}
        result: dict[str, dict[str, Any]] = {}
        for vector_id, vector in vectors.items():
            result[vector_id] = {
                "id": getattr(vector, "id", vector_id),
                "values": getattr(vector, "values", None),
                "metadata": getattr(vector, "metadata", None) or {},
            }
        return result

    def query(
        self,
        vector: list[float],
        top_k: int = 5,
        filter: dict[str, Any] | None = None,
        include_metadata: bool = True,
        include_values: bool = False,
        namespace: str | None = None,
    ) -> list[dict[str, Any]]:
        """Ищет ближайшие векторы по косинусной/евклидовой близости.

        Args:
            vector: Запросный эмбеддинг (list[float]) той же размерности,
                что и векторы в индексе.
            top_k: Сколько ближайших соседей вернуть.
            filter: Опциональный metadata-фильтр Pinecone, например
                ``{"category": {"$eq": "pizza"}}``.
            include_metadata: Если True, в ответ попадает metadata.
            include_values: Если True, в ответ попадают сами эмбеддинги.
            namespace: Namespace для поиска. Если ``None``, используется
                значение, заданное при создании клиента.

        Returns:
            Список совпадений, отсортированный по убыванию score::

                [
                    {
                        "id": "vec-1",
                        "score": 0.92,
                        "values": [...],      # если include_values=True
                        "metadata": {...},    # если include_metadata=True
                    },
                    ...
                ]
        """
        response = self.index.query(
            vector=vector,
            top_k=top_k,
            filter=filter,
            include_metadata=include_metadata,
            include_values=include_values,
            namespace=self._ns(namespace),
        )
        matches = []
        for match in getattr(response, "matches", None) or []:
            matches.append(
                {
                    "id": match.id,
                    "score": match.score,
                    "values": match.values if include_values else None,
                    "metadata": (match.metadata or {}) if include_metadata else {},
                }
            )
        return matches

    def delete(
        self,
        ids: list[str] | None = None,
        *,
        delete_all: bool = False,
        filter: dict[str, Any] | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Удаляет векторы из индекса.

        Нужно передать ровно один из аргументов: ``ids``, ``delete_all``
        или ``filter``.

        Args:
            ids: Список id векторов для удаления.
            delete_all: Если True, удаляет все векторы в namespace.
            filter: Metadata-фильтр, по которому удаляются векторы,
                например ``{"category": {"$eq": "pizza"}}``.
            namespace: Namespace для удаления. Если ``None``, используется
                значение, заданное при создании клиента.

        Returns:
            Словарь ``{"status": "ok"}`` при успешном запросе.

        Raises:
            ValueError: Если не задан ни один способ удаления или задано
                несколько сразу.
        """
        modes = [ids is not None, delete_all, filter is not None]
        if sum(modes) != 1:
            raise ValueError(
                "Укажите ровно один параметр: ids, delete_all=True или filter"
            )

        kwargs: dict[str, Any] = {"namespace": self._ns(namespace)}
        if ids is not None:
            kwargs["ids"] = ids
        elif delete_all:
            kwargs["delete_all"] = True
        else:
            kwargs["filter"] = filter

        self.index.delete(**kwargs)
        return {"status": "ok"}


if __name__ == "__main__":
    client = PineconeClient()
    print("Подключено к индексу:", client.index_name)