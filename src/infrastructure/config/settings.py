"""Application settings loaded from environment variables via pydantic-settings."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """LM Studio connection and LLM generation parameters."""

    model_config = SettingsConfigDict(
        env_file=str(Path.cwd() / ".env"),
        env_file_encoding="utf-8",
    )

    llm_base_url: str = "http://172.27.48.1:8000/v1"
    llm_api_key: str = "lm-studio"
    llm_model: str = "qwen/qwen3-8b"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 1024


def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
