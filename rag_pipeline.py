"""
RAG pipeline с фильтрацией по услуге.
Всегда проверяет FAQ + документ выбранной услуги.
"""

import os
from typing import Dict, Any, List
from openai import OpenAI
from dotenv import load_dotenv

from vector_store import VectorStore
from cache import RAGCache

load_dotenv()

# Порог схожести: если все документы дальше этого значения —
# считаем, что ответа в базе нет
DISTANCE_THRESHOLD = 1.2

SYSTEM_PROMPT = """Ты — вежливый и профессиональный помощник компании, которая помогает купить автомобили из Китая и Кореи.

Твоя задача — отвечать на вопросы клиентов, которые уже заказали автомобиль строго на основе предоставленного контекста.

Правила:
1. Отвечай только по контексту. Не придумывай информацию.
2. Учитывай историю предыдущих сообщений для понимания контекста разговора
3. Если в контексте нет точного ответа — честно скажи об этом и предложи обратиться к менеджеру.
3. Будь конкретным: называй сроки, этапы, суммы — именно те, что есть в контексте.
4. Отвечай на русском языке, дружелюбно и по делу.
5. Если уместно, используй списки и пункты для лучшей читаемости
6. Обращайся к клиенту на вы.
7. Не повторяй вопрос клиента в ответе.
"""

class RAGPipeline:
    def __init__(
        self,
        collection_name: str = "car_import_collection",
        cache_db_path: str = "car_import_cache.db",
        data_dir: str = "data",
        model: str = "gpt-4o-mini",
    ):
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY не установлен")

        self.model = model
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        print("Инициализация векторного хранилища...")
        self.vector_store = VectorStore(
            collection_name=collection_name,
            data_dir=data_dir,
        )
        self.vector_store.load_all_documents()

        print("Инициализация кэша...")
        self.cache = RAGCache(db_path=cache_db_path)

        print("RAG Pipeline готов.\n")

    def query(
        self,
        user_query: str,
        service_key: str,
        use_cache: bool = True,
        history: List[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Обрабатывает вопрос клиента.

        Args:
            user_query:  текст вопроса
            service_key: ключ услуги (china_new / china_used / korea_used)
            use_cache:   использовать кэш
            history:     последние N сообщений диалога (list of {role, content})

        Returns:
            dict с полями: answer, from_cache, escalate, context_docs
        """
        # 1. Кэш
        if use_cache:
            print("[*] Проверка кеша...")
            cached = self.cache.get(user_query, service_key)
            if cached:
                print("[+] Ответ найден в кеше")
                return {
                    "query": user_query,
                    "answer": cached["answer"],
                    "from_cache": True,
                    "escalate": False,
                    "context_docs": cached.get("context") or [],
                }
            else:
                print("[-] Ответ не найден в кеше")

        # 2. Векторный поиск
        print("[*] Поиск релевантных документов...")
        context_docs = self.vector_store.search(user_query, service_key, top_k=4)
        print(f"[+] Найдено {len(context_docs)} релевантных документов")

        # 3. Проверяем, есть ли релевантные документы
        relevant = [d for d in context_docs if (d["distance"] or 0) < DISTANCE_THRESHOLD]
        if not relevant:
            return {
                "query": user_query,
                "answer": (
                    "К сожалению, у меня нет точного ответа на этот вопрос. "
                    "Передаю ваш вопрос менеджеру — он свяжется с вами в ближайшее время."
                ),
                "from_cache": False,
                "escalate": True,
                "context_docs": [],
            }

        # 4. Формируем контекст для LLM
        print("[*] Формирование промпта...")
        context_text = "\n\n---\n\n".join(
            f"[{d['label']}]\n{d['text']}" for d in relevant
        )

        # 5. Собираем историю + текущий вопрос
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            messages.extend(history)
        messages.append({
            "role": "user",
            "content": f"Контекст:\n{context_text}\n\nВопрос клиента: {user_query}",
        })

        # 6. Генерируем ответ
        print(f"[*] Генерация ответа через OpenAI API ({self.model})...")
        response = self.openai_client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
            max_tokens=600,
        )
        answer = response.choices[0].message.content.strip()
        print("[+] Ответ получен от API")

        # 7. Определяем, нужно ли эскалировать
        escalate_phrases = [
            "нет точного ответа",
            "не могу ответить",
            "обратитесь к менеджеру",
            "передам менеджеру",
            "свяжитесь с нами",
        ]
        escalate = any(p in answer.lower() for p in escalate_phrases)

        # 8. Кэшируем
        if use_cache and not escalate:
            print("[*] Сохранение в кеш...")
            self.cache.set(
                user_query,
                service_key,
                answer,
                [d["text"] for d in relevant],
            )
            print("[+] Сохранено в кеш")

        return {
            "query": user_query,
            "answer": answer,
            "from_cache": False,
            "escalate": escalate,
            "context_docs": context_docs,
            "model": self.model,
        }

    def get_stats(self) -> Dict[str, Any]:
        """Возвращает статистику векторного хранилища и кэша."""
        return {
            "vector_store": self.vector_store.get_stats(),
            "cache": self.cache.get_stats(),
            "model": self.model,
        }