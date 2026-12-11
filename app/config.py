"""Settings, read from environment variables or a `.env` file."""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- NVIDIA NIM ---------------------------------------------------------
    nvidia_api_key: SecretStr | None = None
    nim_base_url: str = "https://integrate.api.nvidia.com/v1"
    # Model names change on build.nvidia.com from time to time; override in .env.
    question_model: str = "meta/llama-3.3-70b-instruct"
    # Writes the final prompt from the user's answers.
    enhance_model: str = "meta/llama-3.3-70b-instruct"
    # Reads long reference files with tools. Must support tool calling.
    agent_model: str = "meta/llama-3.3-70b-instruct"
    # Evals only: a different, stronger model grades the output (see evals/).
    judge_model: str = "meta/llama-3.1-405b-instruct"
    request_timeout_s: float = 60.0

    # --- Input limits -------------------------------------------------------
    max_prompt_chars: int = 4000
    max_answers: int = 30

    # --- Reference files (see docs/reference-files.md) -----------------------
    max_files: int = Field(5, ge=0)
    max_upload_bytes: int = 5_000_000  # per uploaded file, before text extraction
    max_file_chars: int = 200_000  # text kept per file
    # Files whose text together is this short go to the model whole; longer
    # ones are read by the tool-calling agent, which picks the parts that matter.
    inline_file_chars: int = 6_000
    # Most file text carried into the model calls and the final prompt.
    max_excerpt_chars: int = 8_000
    agent_max_steps: int = Field(4, ge=1, le=10)

    # --- Question selection (see docs/question-design.md) --------------------
    max_questions: int = Field(5, ge=0)
    # Ask when impact >= ask_min_impact AND confidence <= ask_max_confidence.
    ask_min_impact: int = Field(3, ge=1, le=5)
    ask_max_confidence: int = Field(3, ge=1, le=5)
    # Gaps with impact <= ignore_max_impact are dropped entirely.
    ignore_max_impact: int = Field(1, ge=0, le=5)

    # --- Question phrasing checks --------------------------------------------
    max_question_words: int = 15
    max_question_chars: int = 110


@lru_cache
def get_settings() -> Settings:
    return Settings()
