from openai import OpenAI
import os


class LLMHandler:
    """Генерация ответа LARGE с опорой на фрагменты из векторной памяти."""

    def __init__(self) -> None:
        self.client = OpenAI(
            base_url="https://api.proxyapi.ru/openai/v1",
            api_key=os.getenv("OPENAI_KEY") or os.getenv("OPENAI_API_KEY"),
        )
        self.system_prompt = (
            "Ты — LARGE, Telegram-бот с векторной памятью Pinecone. "
            "Отвечай по-русски, дружелюбно и по делу. "
            "Опирайся на фрагменты из векторной памяти: это тезисы по классическому "
            "маркетингу Котлера и цифровому маркетингу. "
            "Если память не содержит ответа, честно скажи об этом и не выдумывай цитаты."
        )

    def generate(self, message: str, memories: list[dict]) -> str:
        """Собирает промпт из найденных векторов и возвращает ответ модели.

        Args:
            message: Вопрос пользователя.
            memories: Результат Pinecone query (id, score, metadata).

        Returns:
            Текст ответа ассистента.
        """
        lines = []
        for i, item in enumerate(memories, 1):
            text = (item.get("metadata") or {}).get("text", "")
            score = item.get("score")
            if not text:
                continue
            score_str = f"{score:.3f}" if score is not None else "?"
            lines.append(f"{i}. [{score_str}] {text}")
        memory_block = "\n".join(lines) if lines else "Ничего не найдено."

        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": (
                    f"Фрагменты из векторной памяти:\n{memory_block}\n\n"
                    f"Вопрос пользователя: {message}"
                ),
            },
        ]
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.7,
            max_tokens=1000,
        )
        return response.choices[0].message.content
