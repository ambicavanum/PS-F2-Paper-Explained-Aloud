"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
DOTENV_PATH = BASE_DIR / ".env"

# Load the project-local environment file without replacing externally supplied values.
load_dotenv(dotenv_path=DOTENV_PATH, override=False)


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable runtime settings for the application."""

    app_name: str
    environment: str
    log_level: str
    data_dir: Path
    input_dir: Path
    output_dir: Path
    images_dir: Path
    audio_dir: Path
    video_dir: Path
    logs_dir: Path
    prompts_dir: Path
    assets_dir: Path
    ai_model: str | None
    api_key: str | None
    gemini_api_key: str | None
    gemini_model: str
    gemini_temperature: float
    gemini_max_retries: int
    script_max_words: int


def _path_from_environment(name: str, default: Path) -> Path:
    """Return a resolved path from an environment variable or default."""
    return Path(os.getenv(name, str(default))).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build and cache application settings.

    TODO: Add stricter validation once external services are configured.
    """
    data_dir = _path_from_environment("PAPER_EXPLAINER_DATA_DIR", BASE_DIR / "data")
    output_dir = _path_from_environment(
        "PAPER_EXPLAINER_OUTPUT_DIR", data_dir / "output"
    )

    return Settings(
        app_name=os.getenv("PAPER_EXPLAINER_APP_NAME", "Paper, Explained Aloud"),
        environment=os.getenv("PAPER_EXPLAINER_ENV", "development"),
        log_level=os.getenv("PAPER_EXPLAINER_LOG_LEVEL", "INFO").upper(),
        data_dir=data_dir,
        input_dir=_path_from_environment("PAPER_EXPLAINER_INPUT_DIR", data_dir / "input"),
        output_dir=output_dir,
        images_dir=_path_from_environment(
            "PAPER_EXPLAINER_IMAGES_DIR", output_dir / "images"
        ),
        audio_dir=_path_from_environment(
            "PAPER_EXPLAINER_AUDIO_DIR", output_dir / "audio"
        ),
        video_dir=_path_from_environment(
            "PAPER_EXPLAINER_VIDEO_DIR", output_dir / "video"
        ),
        logs_dir=_path_from_environment("PAPER_EXPLAINER_LOGS_DIR", BASE_DIR / "logs"),
        prompts_dir=_path_from_environment(
            "PAPER_EXPLAINER_PROMPTS_DIR", BASE_DIR / "prompts"
        ),
        assets_dir=_path_from_environment(
            "PAPER_EXPLAINER_ASSETS_DIR", BASE_DIR / "assets"
        ),
        ai_model=os.getenv("PAPER_EXPLAINER_AI_MODEL"),
        api_key=os.getenv("PAPER_EXPLAINER_API_KEY"),
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        gemini_model=os.getenv("GEMINI_MODEL", "models/gemini-flash-latest"),
        gemini_temperature=float(os.getenv("GEMINI_TEMPERATURE", "0.2")),
        gemini_max_retries=int(os.getenv("GEMINI_MAX_RETRIES", "3")),
        script_max_words=int(os.getenv("PAPER_EXPLAINER_SCRIPT_MAX_WORDS", "750")),
    )
