"""Application settings for VideOn Local-First Desktop Orchestrator."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


def _parse_str_list(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        if raw.startswith("["):
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(v).strip() for v in parsed if str(v).strip()]
        return [part.strip() for part in raw.split(",") if part.strip()]
    return [str(value).strip()]


class Settings(BaseSettings):
    """Configuration loaded from environment variables (`VIDEON_*`) or `.env`."""

    model_config = SettingsConfigDict(env_prefix="VIDEON_", env_file=".env", extra="ignore")

    app_name: str = "VideOn Desktop Orchestrator"
    version: str = "0.2.0"
    host: str = "127.0.0.1"
    port: int = 8030
    lan_mode: bool = False
    lan_hmac_secret: str = ""

    data_dir: Path = Path("./data")
    media_roots: Annotated[list[Path], NoDecode] = Field(default_factory=lambda: [Path("./data/recordings")])
    scratch_dir: Path = Path("./data/scratch")
    export_dir: Path = Path("./data/exports")
    export_roots: Annotated[list[Path], NoDecode] = Field(default_factory=list)
    scratch_max_gb: float = 20.0
    hf_home: Path = Path("./data/hf_cache")
    db_url: str | None = None
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_fast_model: str = "qwen3.5-fast:9b"
    ollama_reasoning_model: str = "qwen3.5:9b"
    ollama_coder_model: str = "qwen3.5:9b"
    ollama_fallback_model: str = "llama3.1:latest"
    ollama_vision_enabled: bool = True

    whisper_model: str = "large-v3-turbo"
    whisper_fallback_model: str = "small"
    models_dir: Path = Path("./data/models")

    max_vram_gb: float = 6.8
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "https://aldeon.app",
            "https://www.aldeon.app",
            "https://videon.aldeon.app",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ]
    )
    cors_origin_regex: str = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"

    @field_validator("media_roots", "export_roots", mode="before")
    @classmethod
    def _parse_media_roots(cls, value: Any) -> list[Path]:
        return [Path(p) for p in _parse_str_list(value)]

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: Any) -> list[str]:
        return _parse_str_list(value)

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "videon.db"

    @property
    def database_url(self) -> str:
        if self.db_url:
            return self.db_url
        return f"sqlite:///{self.sqlite_path}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
