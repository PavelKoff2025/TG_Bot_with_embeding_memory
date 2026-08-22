import asyncio
import logging
import os
from pathlib import Path

from aiogram import Bot, Dispatcher, types
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.exceptions import TelegramNetworkError
from aiogram.filters import Command
from dotenv import load_dotenv

from embeddings import get_embedding
from llm_handler import LLMHandler
from pine import PineconeClient

load_dotenv(Path(__file__).resolve().parent / ".env")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

bot = Bot(
    token=os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("LARGE_TOKEN"),
    session=AiohttpSession(timeout=60),
)
dp = Dispatcher()
pine = PineconeClient(index_name="large")
llm = LLMHandler()
TOP_K = 5


def search_memory(query: str, top_k: int = TOP_K) -> list[dict]:
    """Ищет ближайшие фразы в индексе large."""
    return pine.query(vector=get_embedding(query), top_k=top_k, include_metadata=True)


def format_matches(matches: list[dict]) -> str:
    if not matches:
        return "В векторной памяти ничего не нашлось."
    lines = []
    for i, item in enumerate(matches, 1):
        text = (item.get("metadata") or {}).get("text", "—")
        score = item.get("score")
        score_str = f"{score:.3f}" if score is not None else "?"
        lines.append(f"{i}. score={score_str}\n{text}")
    return "\n\n".join(lines)


@dp.message(Command("start"))
async def start(message: types.Message):
    stats = pine.index.describe_index_stats()
    total = getattr(stats, "total_vector_count", None) or 0
    await message.answer(
        "Привет! Я LARGE — бот с векторной памятью Pinecone.\n\n"
        f"Индекс: large\n"
        f"Векторов в памяти: {total}\n\n"
        "Напиши вопрос про маркетинг (Котлер или диджитал) — "
        "я найду близкие тезисы и отвечу по ним.\n\n"
        "Команды:\n"
        "/search запрос — показать сырые совпадения из Pinecone\n"
        "/stats — статистика индекса"
    )


@dp.message(Command("stats"))
async def stats(message: types.Message):
    info = pine.index.describe_index_stats()
    total = getattr(info, "total_vector_count", None) or 0
    dimension = getattr(info, "dimension", None) or "—"
    await message.answer(
        "Статистика векторной памяти:\n"
        f"• Индекс: large\n"
        f"• Векторов: {total}\n"
        f"• Размерность: {dimension}\n"
        f"• Тип: Pinecone (долгосрочная)"
    )


@dp.message(Command("search"))
async def search(message: types.Message):
    query = (message.text or "").partition(" ")[2].strip()
    if not query:
        await message.answer("Напиши так: /search что такое 4P")
        return
    await message.answer("Ищу в векторной памяти...")
    matches = await asyncio.to_thread(search_memory, query)
    await message.answer(format_matches(matches))


@dp.message()
async def handle(message: types.Message):
    user_text = message.text or ""
    if not user_text.strip():
        return

    await message.answer("Ищу в памяти и думаю...")
    matches = await asyncio.to_thread(search_memory, user_text)
    reply = await asyncio.to_thread(llm.generate, user_text, matches)
    await message.answer(reply)

    user_id = message.from_user.id if message.from_user else "?"
    logger.info("LARGE | User %s: %s -> %s", user_id, user_text[:50], reply[:50])


async def main():
    if not bot.token:
        raise ValueError("Не задан TELEGRAM_BOT_TOKEN или LARGE_TOKEN в .env")
    logger.info("LARGE бот запущен, индекс Pinecone: large")
    while True:
        try:
            await dp.start_polling(bot)
            break
        except TelegramNetworkError as exc:
            logger.warning("Telegram недоступен (%s), повтор через 5 с", exc)
            await asyncio.sleep(5)


if __name__ == "__main__":
    asyncio.run(main())
