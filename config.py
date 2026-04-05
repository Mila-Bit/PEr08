import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    telegram_token: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    gpt_model: str = os.getenv("GPT_MODEL", "gpt-4o-mini")
    # Уровень логов бота: DEBUG, INFO, WARNING, ERROR (см. logging)
    log_level: str = os.getenv("LOG_LEVEL", "INFO")


settings = Settings()
