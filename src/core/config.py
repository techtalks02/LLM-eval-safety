import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "LLM Evaluation & AI Safety Platform"
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    DEFAULT_EVAL_MODEL: str = os.getenv("DEFAULT_EVAL_MODEL", "gemini-3.5-flash-lite")

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()