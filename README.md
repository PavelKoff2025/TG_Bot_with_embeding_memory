<div align="center">

# LARGE · Vector Memory Bot

**Telegram-бот с долгосрочной векторной памятью на Pinecone**

Вопрос эмбеддится, из индекса поднимаются ближайшие тезисы, GPT отвечает уже по найденному контексту.

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Telegram](https://img.shields.io/badge/Telegram-Bot_API-26A5E4?logo=telegram&logoColor=white)](https://core.telegram.org/bots)
[![Pinecone](https://img.shields.io/badge/Pinecone-Vector_DB-000000?logo=databricks&logoColor=white)](https://www.pinecone.io/)
[![OpenAI](https://img.shields.io/badge/OpenAI-embeddings_+_gpt--4o--mini-412991?logo=openai&logoColor=white)](https://openai.com/)
[![aiogram](https://img.shields.io/badge/aiogram-3.x-2AABEE)](https://docs.aiogram.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

[Репозиторий](https://github.com/PavelKoff2025/TG_Bot_with_embeding_memory)

</div>

---

## Зачем это

Обычный чат-бот помнит только текущий промпт. Здесь память — **семантический индекс**: 100 маркетинговых фраз (Котлер и диджитал) лежат в Pinecone как векторы. Бот ищет не по ключевым словам, а по смыслу.

| | Без векторной памяти | LARGE в этом проекте |
|---|---|---|
| Память | нет / только SQLite-история | индекс Pinecone `large` |
| Поиск | точное совпадение | ближайшие соседи по эмбеддингу |
| После рестарта | контекст теряется | знание остаётся в облаке |
| Ответ модели | «из головы» | RAG: сначала нашёл, потом ответил |

---

## Как устроено

```mermaid
flowchart LR
    A[Сообщение в Telegram] --> B[text-embedding-3-small]
    B --> C[Pinecone query]
    C --> D[top-5 тезисов]
    D --> E[gpt-4o-mini]
    E --> F[Ответ в чат]
```

1. Пользователь пишет вопрос.
2. `get_embedding()` строит вектор размерности **512** (`text-embedding-3-small` через [ProxyAPI](https://proxyapi.ru/)).
3. `PineconeClient.query()` возвращает ближайшие фразы из индекса `large`.
4. `LLMHandler` подмешивает найденные фрагменты в системный промпт и генерирует ответ.

---

## Стек

`Python 3.11` · `aiogram 3` · `Pinecone` · `OpenAI embeddings` · `gpt-4o-mini` · `python-dotenv`

| Файл | Роль |
|---|---|
| `bot.py` | Telegram-бот LARGE: `/start`, `/search`, `/stats`, RAG-ответы |
| `pine.py` | Клиент Pinecone: connect, upsert, fetch, query, delete |
| `embeddings.py` | Эмбеддинги под индекс 512 измерений |
| `llm_handler.py` | Генерация ответа по найденным векторам |
| `test.py` | 100 фраз и загрузка их в индекс |

---

## Быстрый старт

Нужны: ключ OpenAI / ProxyAPI, ключ Pinecone, токен бота из [@BotFather](https://t.me/BotFather), индекс **dense / 512 / cosine**.

```bash
git clone https://github.com/PavelKoff2025/TG_Bot_with_embeding_memory.git
cd TG_Bot_with_embeding_memory

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
```

Заполните `.env`:

```env
OPENAI_KEY=sk-...
PINECONE_API_KEY=pcsk_...
PINECONE_INDEX_NAME=large
TELEGRAM_BOT_TOKEN=123456:ABC...
```

Загрузка векторной памяти (один раз):

```bash
python test.py
```

Запуск бота:

```bash
python bot.py
```

В Telegram: `/start` → вопрос вроде «что такое 4P» или `/search SEO`.

---

## Команды бота

| Команда | Что делает |
|---|---|
| `/start` | Приветствие и число векторов в индексе |
| `/search запрос` | Сырые совпадения: `id`, score, текст |
| `/stats` | Размерность и количество векторов |
| любой текст | Поиск по смыслу + ответ модели |

---

## База знаний

В индексе **100 тезисов**:

- 50 — классический маркетинг по Котлеру: 4P, STP, жизненный цикл, ценность для клиента;
- 50 — диджитал: SEO, контент, таргет, SMM, email, воронки, ретаргетинг, юнит-экономика.

Примеры семантического поиска:

| Запрос | Ближайший `id` |
|---|---|
| Что такое комплекс 4P? | `8` — определение 4P |
| Как сегментировать рынок? | `38` — позиционирование бренда |
| Зачем SEO? | `50` — поисковое намерение |
| Как считать CAC и LTV? | `91`, `89` — payback и CAC |
| Ретаргетинг и блогеры | `84`, `80` |

---

## Этапы работы

1. **Индекс и эмбеддинги.** Создан Pinecone-индекс `large`, подключена модель `text-embedding-3-small`, проверено создание вектора.
2. **Загрузка данных.** В индекс записано 100 фраз с metadata `{"text": "..."}`.
3. **Поиск по смыслу.** Запросы возвращают релевантные `id` и тексты, бот отвечает по найденному контексту.

---

## Безопасность

Ключи живут только в `.env` и **не попадают в git**. Для публикации используйте `.env.example`.

---

## Лицензия

MIT. См. [LICENSE](./LICENSE).
