from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
import os

load_dotenv(Path(__file__).resolve().parent / ".env")

openai_client = OpenAI(
    base_url="https://api.proxyapi.ru/openai/v1",
    api_key=os.getenv("OPENAI_KEY"),
)


def get_embedding(text: str) -> list[float]:
    """Строит эмбеддинг текста под индекс large (512 измерений)."""
    response = openai_client.embeddings.create(
        input=text,
        model="text-embedding-3-small",
        dimensions=512,
    )
    return response.data[0].embedding
