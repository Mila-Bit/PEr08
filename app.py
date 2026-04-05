"""
Консольное приложение для взаимодействия с RAG ассистентом (API mode).
"""

import sys
import os
from pathlib import Path
from dotenv import load_dotenv
from rag_pipeline import RAGPipeline

env_path = Path(__file__).parent / '.env'
if env_path.exists():
    load_dotenv(env_path)
else:
    load_dotenv()

SERVICE_LABELS = {
    "1": ("china_new",  "🇨🇳 Новый авто из Китая"),
    "2": ("china_used", "🇨🇳 БУ авто из Китая"),
    "3": ("korea_used", "🇰🇷 БУ авто из Кореи"),
}


def print_banner():
    """Вывод приветственного баннера."""
    banner = """
╔══════════════════════════════════════════════════════════╗
║       RAG Ассистент — Импорт автомобилей                ║
║  Retrieval-Augmented Generation через OpenAI API        ║
╚══════════════════════════════════════════════════════════╝
    """
    print(banner)
    print("Введите 'exit' или 'quit' для выхода")
    print("Введите 'stats' для просмотра статистики")
    print("Введите 'clear' для очистки кеша")
    print("Введите 'service' для смены услуги\n")


def choose_service() -> tuple[str, str]:
    """Выбор услуги в консоли. Возвращает (service_key, label)."""
    print("\n Выбери услугу:")
    for num, (_, label) in SERVICE_LABELS.items():
        print(f"   {num}. {label}")

    while True:
        choice = input("\nНомер услуги (1/2/3): ").strip()
        if choice in SERVICE_LABELS:
            service_key, label = SERVICE_LABELS[choice]
            print(f"\n✅ Выбрана услуга: {label}\n")
            return service_key, label
        print("⚠️  Введи 1, 2 или 3")


def print_response(result: dict, service_label: str):
    """
    Форматированный вывод ответа.

    Args:
        result:        словарь с результатом запроса
        service_label: читаемое название выбранной услуги
    """
    print(f"\n{'─'*60}")
    print(f"📝 Вопрос: {result['query']}")
    print(f"🔎 Услуга: {service_label}")
    print(f"{'─'*60}")

    if result['from_cache']:
        print("💾 Источник: КЕШ")
        if 'cached_at' in result:
            print(f"   Сохранено: {result['cached_at']}")
    else:
        print(f"🌐 Источник: OpenAI API ({result.get('model', 'LLM')})")
        print(f"   Использовано документов: {len(result.get('context_docs', []))}")

    print(f"\n💬 Ответ:\n{result['answer']}")

    if result.get('escalate'):
        print("\n⚠️  Вопрос будет передан менеджеру.")

    # Показать контекст (опционально)
    if not result['from_cache'] and result.get('context_docs'):
        print(f"\n📚 Использованный контекст:")
        for i, doc in enumerate(result['context_docs'][:2], 1):
            preview = doc['text'][:150] + "..." if len(doc['text']) > 150 else doc['text']
            print(f"   {i}. {preview}")

    print(f"{'─'*60}\n")


def print_stats(pipeline: RAGPipeline):
    """
    Вывод статистики системы.

    Args:
        pipeline: экземпляр RAG pipeline
    """
    stats = pipeline.get_stats()

    print(f"\n{'═'*60}")
    print("📊 СТАТИСТИКА СИСТЕМЫ")
    print(f"{'═'*60}")

    print("\n🗄️  Векторное хранилище:")
    print(f"   Коллекция: {stats['vector_store']['name']}")
    print(f"   Документов: {stats['vector_store']['count']}")
    print(f"   Директория: {stats['vector_store']['persist_directory']}")

    print("\n💾 Кеш:")
    print(f"   Записей: {stats['cache']['total_entries']}")
    print(f"   Размер БД: {stats['cache']['db_size_mb']:.2f} MB")
    if stats['cache']['oldest_entry']:
        print(f"   Первая запись: {stats['cache']['oldest_entry']}")
    if stats['cache']['newest_entry']:
        print(f"   Последняя запись: {stats['cache']['newest_entry']}")

    print(f"\n🤖 Модель: {stats['model']}")
    print(f"{'═'*60}\n")


def main():
    """Главная функция приложения."""
    print_banner()

    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Ошибка: переменная окружения OPENAI_API_KEY не установлена")
        print("\nУстановите её следующим образом:")
        print("  Windows (PowerShell): $env:OPENAI_API_KEY='your-key'")
        print("  Windows (CMD): set OPENAI_API_KEY=your-key")
        print("  Linux/Mac: export OPENAI_API_KEY='your-key'")
        sys.exit(1)

    try:
        print("🚀 Инициализация системы...\n")
        pipeline = RAGPipeline(
            collection_name="car_import_collection",
            cache_db_path="car_import_cache.db",
            data_dir="data",
            model="gpt-4o-mini",
        )
        print("\n✅ Система готова к работе!\n")

    except Exception as e:
        print(f"❌ Ошибка инициализации: {e}")
        sys.exit(1)

    # Выбор услуги перед началом работы
    service_key, service_label = choose_service()

    # Основной цикл взаимодействия
    while True:
        try:
            user_input = input("💭 Ваш вопрос: ").strip()

            if user_input.lower() in ['exit', 'quit', 'q']:
                print("\n👋 До свидания!")
                break

            if user_input.lower() == 'stats':
                print_stats(pipeline)
                continue

            if user_input.lower() == 'clear':
                confirm = input("⚠️  Вы уверены, что хотите очистить кеш? (yes/no): ")
                if confirm.lower() in ['yes', 'y', 'да']:
                    pipeline.cache.clear()
                    print("✅ Кеш очищен")
                continue

            if user_input.lower() == 'service':
                service_key, service_label = choose_service()
                continue

            if not user_input:
                print("⚠️  Пожалуйста, введите вопрос\n")
                continue

            result = pipeline.query(
                user_query=user_input,
                service_key=service_key,
            )

            print_response(result, service_label)

        except KeyboardInterrupt:
            print("\n\n👋 Прервано пользователем. До свидания!")
            break
        except Exception as e:
            print(f"\n❌ Ошибка: {e}\n")


if __name__ == "__main__":
    main()
