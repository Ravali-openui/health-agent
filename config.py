"""
config.py — Central settings loaded from .env
All modules import settings from here. Never hardcode keys anywhere else.
"""
from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache


class Settings(BaseSettings):
    # LLM
    openai_api_key: str = Field(default="", env="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="", env="ANTHROPIC_API_KEY")
    llm_model: str = Field(default="gpt-4o", env="LLM_MODEL")

    # STT
    stt_provider: str = Field(default="local", env="STT_PROVIDER")
    whisper_model_size: str = Field(default="base", env="WHISPER_MODEL_SIZE")
    deepgram_api_key: str = Field(default="", env="DEEPGRAM_API_KEY")

    # TTS
    tts_provider: str = Field(default="gtts", env="TTS_PROVIDER")
    elevenlabs_api_key: str = Field(default="", env="ELEVENLABS_API_KEY")
    tts_language_default: str = Field(default="en", env="TTS_LANGUAGE_DEFAULT")

    # Telephony
    twilio_account_sid: str = Field(default="", env="TWILIO_ACCOUNT_SID")
    twilio_auth_token: str = Field(default="", env="TWILIO_AUTH_TOKEN")
    twilio_phone_number: str = Field(default="", env="TWILIO_PHONE_NUMBER")
    skip_telephony: bool = Field(default=True, env="SKIP_TELEPHONY")

    # Database
    database_url: str = Field(
        default="sqlite+aiosqlite:///./health_agent.db",
        env="DATABASE_URL"
    )

    # Redis
    redis_url: str = Field(default="redis://localhost:6379", env="REDIS_URL")
    use_redis: bool = Field(default=False, env="USE_REDIS")

    # App
    app_host: str = Field(default="0.0.0.0", env="APP_HOST")
    app_port: int = Field(default=8000, env="APP_PORT")
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    latency_log_file: str = Field(default="logs/latency.jsonl", env="LATENCY_LOG_FILE")

    # Languages
    supported_languages: str = Field(default="en,hi,ta", env="SUPPORTED_LANGUAGES")
    default_language: str = Field(default="en", env="DEFAULT_LANGUAGE")

    @property
    def supported_languages_list(self) -> list[str]:
        return [l.strip() for l in self.supported_languages.split(",")]

    @property
    def has_openai(self) -> bool:
        return bool(self.openai_api_key and self.openai_api_key.startswith("sk-"))

    @property
    def has_anthropic(self) -> bool:
        return bool(self.anthropic_api_key)

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
