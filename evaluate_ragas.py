"""
Оценка качества RAG системы через RAGAS.
Ground truth написан вручную на основе исходных документов.
"""

import os
import sys
import math
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).parent / '.env'
if env_path.exists():
    load_dotenv(env_path)
else:
    load_dotenv()

from datasets import Dataset
from ragas import evaluate

try:
    from ragas.metrics._faithfulness import Faithfulness
    from ragas.metrics._context_precision import ContextPrecision
    faithfulness = Faithfulness
    context_precision = ContextPrecision
except ImportError:
    try:
        from ragas.metrics.collections import faithfulness, context_precision
    except ImportError:
        from ragas.metrics import faithfulness, context_precision

from rag_pipeline import RAGPipeline


# Тестовые вопросы с эталонными ответами.
# service_key определяет в каких документах искать ответ (FAQ + документ услуги).

EVALUATION_QUESTIONS = [
    {
        "question":     "Сколько дней занимает доставка авто до Хоргоса?",
        "ground_truth": "Доставка автомобиля до Хоргоса занимает около 14 дней.",
        "service_key":  "china_new",
    },
    {
        "question":     "Сколько дней занимает растаможка в Саратове?",
        "ground_truth": "Растаможка в Саратове занимает около 3-4 рабочих дней.",
        "service_key":  "china_new",
    },
    {
        "question":     "В какие часы вы работаете?",
        "ground_truth": "Рабочее время: ежедневно с 9:00 до 17:00. Мы с радостью ответим на все ваши вопросы",
        "service_key":  "china_new",
    },
    {
        "question":     "Зачем нужна нотариальная доверенность?",
        "ground_truth": "Нотариальная доверенность нужна для оформления транзитных документов при отправке автомобиля из Хоргоса в Саратов.",
        "service_key":  "china_used",
    },
    {
        "question":     "Сколько времени занимает поиск автомобиля в Корее?",
        "ground_truth": "Поиск и осмотры автомобилей до выкупа занимают от 1 до 4 недель, в зависимости от количества вариантов в продаже.",
        "service_key":  "korea_used",
    },
    {
        "question":     "Как получить второй ключ и видеорегистратор?",
        "ground_truth": "Второй ключ и видеорегистратор отправляются отдельной посылкой, чтобы исключить их потерю. О поступлении уведомляют отдельно.",
        "service_key":  "korea_used",
    },
]


def prepare_dataset(pipeline: RAGPipeline) -> tuple[Dataset, list]:
    """
    Проходит по списку вопросов, получает ответы от RAG и собирает датасет для RAGAS.

    Returns:
        dataset      — Dataset для RAGAS
        all_questions — список вопросов для детального вывода
    """
    questions_list     = []
    answers_list       = []
    contexts_list      = []
    ground_truths_list = []
    all_questions      = []

    print("[*] Получение ответов от RAG системы...\n")

    total = len(EVALUATION_QUESTIONS)

    for i, item in enumerate(EVALUATION_QUESTIONS, 1):
        question     = item["question"]
        ground_truth = item["ground_truth"]
        service_key  = item["service_key"]

        print(f"  {i}/{total}: {question}")

        result = pipeline.query(
            user_query=question,
            service_key=service_key,
            use_cache=False,
        )

        questions_list.append(question)
        answers_list.append(result["answer"])

        context_docs  = result.get("context_docs") or []
        context_texts = [doc["text"] for doc in context_docs if "text" in doc]
        contexts_list.append(context_texts if context_texts else [""])

        ground_truths_list.append(ground_truth)
        all_questions.append(question)

        print(f"    [+] Ответ получен")

    print()

    dataset = Dataset.from_dict({
        "question":     questions_list,
        "answer":       answers_list,
        "contexts":     contexts_list,
        "ground_truth": ground_truths_list,
    })

    return dataset, all_questions


def evaluate_rag_system():
    print("=" * 70)
    print("ОЦЕНКА КАЧЕСТВА RAG-СИСТЕМЫ ЧЕРЕЗ RAGAS")
    print("=" * 70)
    print()

    if not os.getenv("OPENAI_API_KEY"):
        print("[ОШИБКА] OPENAI_API_KEY не установлен")
        sys.exit(1)

    try:
        print("[*] Инициализация RAG системы...\n")
        pipeline = RAGPipeline(
            collection_name="car_import_collection",
            cache_db_path="car_import_cache.db",
            data_dir="data",
            model="gpt-4o-mini",
        )
        print("\n[OK] RAG система готова к оценке\n")
    except Exception as e:
        print(f"[ОШИБКА] {e}")
        sys.exit(1)

    print("=" * 70)
    dataset, all_questions = prepare_dataset(pipeline)
    print("=" * 70)

    print(f"\n[*] Итого вопросов: {len(all_questions)}")
    print("[*] Запуск оценки метрик RAGAS...")
    print("    Метрики: Faithfulness, Context Precision")
    print("    (займёт 2-4 минуты)\n")

    metrics_to_use = [faithfulness(), context_precision()]

    try:
        result = evaluate(dataset=dataset, metrics=metrics_to_use)
    except Exception as e:
        print(f"[ОШИБКА] Ошибка при оценке: {e}")
        sys.exit(1)

    # ── Средние значения ──────────────────────────────────────
    def safe_avg(values):
        clean = [v for v in values if not (isinstance(v, float) and math.isnan(v))]
        return sum(clean) / len(clean) if clean else 0

    avg_faithfulness      = safe_avg(result['faithfulness'])
    avg_context_precision = safe_avg(result['context_precision'])
    avg_score             = (avg_faithfulness + avg_context_precision) / 2

    print("\n" + "=" * 70)
    print("РЕЗУЛЬТАТЫ ОЦЕНКИ")
    print("=" * 70)
    print()
    print("[МЕТРИКИ] Средние значения:")
    print(f"   Faithfulness (точность ответа):          {avg_faithfulness:.4f}")
    print(f"   Context Precision (точность контекста):  {avg_context_precision:.4f}")
    print(f"\n{'─'*70}")
    print(f"[ИТОГО] Средний балл: {avg_score:.4f}")

    if avg_score >= 0.7:
        print("   Оценка: Отличное качество! [OK]")
    elif avg_score >= 0.5:
        print("   Оценка: Удовлетворительное качество [!]")
        print("   Рекомендуется улучшить промпты или размер чанков.")
    else:
        print("   Оценка: Требует значительного улучшения [X]")
        print("   Пересмотри стратегию chunking или качество документов.")

    # ── Детали по каждому вопросу ─────────────────────────────
    print("\n" + "=" * 70)
    print("ДЕТАЛЬНЫЕ РЕЗУЛЬТАТЫ ПО ВОПРОСАМ")
    print("=" * 70)

    for i, question in enumerate(all_questions):
        print(f"\n  {i+1}. {question}")

        faith_val = result['faithfulness'][i]
        cp_val    = result['context_precision'][i]

        faith_str = f"{faith_val:.4f}" if not (isinstance(faith_val, float) and math.isnan(faith_val)) else "н/д"
        cp_str    = f"{cp_val:.4f}"    if not (isinstance(cp_val, float)    and math.isnan(cp_val))    else "н/д"

        print(f"     Faithfulness:       {faith_str}")
        print(f"     Context Precision:  {cp_str}")

    print("\n" + "=" * 70)
    print("[OK] Оценка завершена!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    evaluate_rag_system()