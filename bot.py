"""
Telegram-бот для ответов на вопросы клиентов по импорту автомобилей.

Логика:
1. /start → приветствие + выбор услуги (inline-кнопки)
2. Пользователь выбирает услугу → сохраняется в user_state
3. Пользователь пишет вопрос → RAG отвечает (FAQ + документ услуги)
4. Если ответа нет → "Передаю менеджеру"
5. /service → сменить услугу в любой момент
6. История: последние 10 сообщений
"""

import logging
import time
from collections import deque
from typing import Dict

import telebot
from telebot.types import InlineKeyboardMarkup, InlineKeyboardButton

from config import settings
from rag_pipeline import RAGPipeline


def _setup_logging() -> None:
    """Настройка корневого логгера: формат, уровень из LOG_LEVEL, меньше шума от HTTP/TeleBot."""
    level_name = (settings.log_level or "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    # Чат-трафик TeleBot и HTTP оставляем тише, чтобы не забивать лог
    logging.getLogger("telebot").setLevel(max(logging.WARNING, level))
    logging.getLogger("urllib3").setLevel(max(logging.WARNING, level))
    logging.getLogger("requests").setLevel(max(logging.WARNING, level))


_setup_logging()
logger = logging.getLogger(__name__)


def _user_label(message=None, from_user=None) -> str:
    """Краткая метка пользователя для логов (без PII в избытке)."""
    u = from_user or (getattr(message, "from_user", None) if message else None)
    if u is None:
        return "unknown"
    uname = getattr(u, "username", None) or ""
    uid = getattr(u, "id", "?")
    return f"@{uname}" if uname else f"id={uid}"


def _preview_text(text: str, max_len: int = 120) -> str:
    """Укороченный фрагмент текста для отладочных логов."""
    t = text.replace("\n", " ").strip()
    if len(t) <= max_len:
        return t
    return t[: max_len - 3] + "..."

bot = telebot.TeleBot(settings.telegram_token)
pipeline = RAGPipeline(model=settings.gpt_model)

# ── Состояние пользователей ──────────────────────────────────
# { chat_id: { "service": "china_new", "history": deque([{role, content}, ...]) } }
user_state: Dict[int, dict] = {}

SERVICE_LABELS = {
    "china_new":  "🇨🇳 Новый авто из Китая",
    "china_used": "🇨🇳 БУ авто из Китая",
    "korea_used": "🇰🇷 БУ авто из Кореи",
}

HISTORY_LIMIT = 10  # максимум сообщений в памяти


# ── Вспомогательные функции ──────────────────────────────────

def get_service_keyboard() -> InlineKeyboardMarkup:
    kb = InlineKeyboardMarkup(row_width=1)
    for key, label in SERVICE_LABELS.items():
        kb.add(InlineKeyboardButton(label, callback_data=f"service:{key}"))
    return kb


def get_state(chat_id: int) -> dict:
    if chat_id not in user_state:
        user_state[chat_id] = {
            "service": None,
            "history": deque(maxlen=HISTORY_LIMIT),
        }
    return user_state[chat_id]


def add_to_history(chat_id: int, role: str, content: str):
    state = get_state(chat_id)
    state["history"].append({"role": role, "content": content})


def format_history(chat_id: int):
    return list(get_state(chat_id)["history"])


# ── Хэндлеры ─────────────────────────────────────────────────

@bot.message_handler(commands=["start"])
def cmd_start(message):
    chat_id = message.chat.id
    # Сбрасываем состояние при старте
    user_state[chat_id] = {"service": None, "history": deque(maxlen=HISTORY_LIMIT)}
    logger.info(
        "Команда /start | chat_id=%s | user=%s",
        chat_id,
        _user_label(message),
    )

    bot.send_message(
        chat_id,
        "👋 Здравствуйте! Я бот-помощник по сопровождению клиентов, заказавших автомобиль из Китая или Кореи. Я могу помочь вам с информацией о процессе поиска и доставки автомобиля.\n\n"
        "Для начала выберите услугу, которая вас интересует:",
        reply_markup=get_service_keyboard(),
    )


@bot.message_handler(commands=["service"])
def cmd_service(message):
    logger.info(
        "Команда /service | chat_id=%s | user=%s",
        message.chat.id,
        _user_label(message),
    )
    bot.send_message(
        message.chat.id,
        "Выбери услугу:",
        reply_markup=get_service_keyboard(),
    )


@bot.message_handler(commands=["help"])
def cmd_help(message):
    logger.info(
        "Команда /help | chat_id=%s | user=%s",
        message.chat.id,
        _user_label(message),
    )
    bot.send_message(
        message.chat.id,
        "ℹ️ Как пользоваться ботом:\n\n"
        "1. Выбери услугу через /service или кнопки\n"
        "2. Задай любой вопрос по срокам, этапам, документам, оплате\n"
        "3. Если бот не знает ответа — вопрос передаётся менеджеру\n\n"
        "Команды:\n"
        "/start — начать заново\n"
        "/service — сменить услугу\n"
        "/help — это сообщение",
    )


@bot.callback_query_handler(func=lambda call: call.data.startswith("service:"))
def handle_service_choice(call):
    chat_id = call.message.chat.id
    service_key = call.data.split(":", 1)[1]

    state = get_state(chat_id)
    state["service"] = service_key
    state["history"].clear()  # При смене услуги история сбрасывается

    label = SERVICE_LABELS.get(service_key, service_key)
    logger.info(
        "Выбор услуги | chat_id=%s | service=%s | user=%s",
        chat_id,
        service_key,
        _user_label(call.message, getattr(call, "from_user", None)),
    )

    bot.edit_message_text(
        f"✅ Выбрана услуга: *{label}*\n\n"
        "Теперь задайте свой вопрос — я отвечу на основе информации по этой услуге и общего FAQ.",
        chat_id=chat_id,
        message_id=call.message.message_id,
        parse_mode="Markdown",
    )
    bot.answer_callback_query(call.id)


@bot.message_handler(func=lambda m: True, content_types=["text"])
def handle_question(message):
    chat_id = message.chat.id
    state = get_state(chat_id)
    text = message.text.strip()

    # Игнорируем команды
    if text.startswith("/"):
        return

    # Если услуга не выбрана
    if not state["service"]:
        logger.warning(
            "Вопрос без выбранной услуги | chat_id=%s | user=%s",
            chat_id,
            _user_label(message),
        )
        bot.send_message(
            chat_id,
            "Сначала выбери услугу 👇",
            reply_markup=get_service_keyboard(),
        )
        return

    # Показываем статус обработки
    status_msg = bot.send_message(chat_id, "⏳ Ищу ответ...")
    logger.info(
        "Запрос RAG | chat_id=%s | service=%s | len=%s | user=%s",
        chat_id,
        state["service"],
        len(text),
        _user_label(message),
    )
    logger.debug("Текст вопроса (preview): %s", _preview_text(text))

    t0 = time.perf_counter()
    try:
        result = pipeline.query(
            user_query=text,
            service_key=state["service"],
            use_cache=True,
            history=format_history(chat_id),
        )
    except Exception:
        logger.exception(
            "Ошибка RAG pipeline | chat_id=%s | service=%s | user=%s",
            chat_id,
            state["service"],
            _user_label(message),
        )
        bot.edit_message_text(
            "⚠️ Произошла ошибка при обработке вопроса. Попробуй позже.",
            chat_id=chat_id,
            message_id=status_msg.message_id,
        )
        return

    answer = result["answer"]
    from_cache = result["from_cache"]
    escalate = result["escalate"]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "Ответ RAG | chat_id=%s | service=%s | cache=%s | escalate=%s | %.0f ms | ans_len=%s",
        chat_id,
        state["service"],
        from_cache,
        escalate,
        elapsed_ms,
        len(answer) if answer else 0,
    )

    # Добавляем в историю
    add_to_history(chat_id, "user", text)
    add_to_history(chat_id, "assistant", answer)

    # Формируем финальный текст
    cache_note = " _(из кэша)_" if from_cache else ""
    service_label = SERVICE_LABELS.get(state["service"], "")

    full_answer = f"*{service_label}*{cache_note}\n\n{answer}"

    # Если эскалация — добавляем предложение сменить тему
    if escalate:
        full_answer += "\n\n_Если вопрос по другой услуге — используй /service_"

    bot.edit_message_text(
        full_answer,
        chat_id=chat_id,
        message_id=status_msg.message_id,
        parse_mode="Markdown",
    )


# ── Запуск ────────────────────────────────────────────────────

if __name__ == "__main__":
    if not settings.telegram_token:
        logger.error("TELEGRAM_BOT_TOKEN не задан — бот не может запуститься.")
        raise SystemExit(1)
    logger.info(
        "Старт бота | model=%s | log_level=%s",
        settings.gpt_model,
        settings.log_level,
    )
    logger.info("Бот запущен. Ожидаем сообщения...")
    try:
        bot.infinity_polling(allowed_updates=["message", "callback_query"])
    except KeyboardInterrupt:
        logger.info("Остановка бота (KeyboardInterrupt).")
    except Exception:
        logger.exception("Критическая ошибка polling")
        raise

