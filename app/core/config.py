"""Application settings for VideOn Local-First Desktop Orchestrator."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration loaded from environment variables (`VIDEON_*`) or `.env`."""

    model_config = SettingsConfigDict(env_prefix="VIDEON_", env_file=".env", extra="ignore")

    app_name: str = "VideOn Desktop Orchestrator"
    version: str = "0.1.0"
    host: str = "127.0.0.1"
    port: int = 8030
    lan_mode: bool = False
    lan_hmac_secret: str = ""

    data_dir: Path = Path("./data")
    media_roots: list[Path] = Field(default_factory=lambda: [Path("./data/recordings")])
    scratch_dir: Path = Path("./data/scratch")
    export_dir: Path = Path("./data/exports")
    scratch_max_gb: float = 20.0
    hf_home: Path = Path("./data/hf_cache")
    db_url: str | None = None

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_fast_model: str = "qwe3.5-fast"
    ollama_reasoning_model: str = "qwen3.5"
    ollama_coder_model: str = "qwen3-coder"
    ollama_fallback_model: str = "llama3.1"

    max_vram_gb: float = 6.8
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "https://aldeon.app",
            "https://videon.aldeon.app",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )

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
