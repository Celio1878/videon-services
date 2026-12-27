"""Shared pytest fixtures for VideOn tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.ingest.runner import MediaRunnerHandle
from app.llm.ollama import LLMProviderHandle
from app.main import create_app
from app.stt.provider import STTProviderHandle
from app.vision.analyzer import VisionAnalyzerHandle
from tests.fakes import (
    create_fake_llm_provider,
    create_fake_media_runner,
    create_fake_stt_provider,
    create_fake_vision_analyzer,
)


@pytest.fixture()
def tmp_settings(tmp_path: Path) -> Settings:
    recordings = tmp_path / "recordings"
    recordings.mkdir(parents=True, exist_ok=True)
    return Settings(
        data_dir=tmp_path / "data",
        media_roots=[recordings],
        scratch_dir=tmp_path / "scratch",
        export_dir=tmp_path / "exports",
        hf_home=tmp_path / "hf_cache",
        scratch_max_gb=0.001,  # ~1 MB for deterministic LRU eviction testing
        lan_mode=False,
    )


@pytest.fixture()
def fake_providers() -> tuple[MediaRunnerHandle, STTProviderHandle, VisionAnalyzerHandle, LLMProviderHandle]:
    return (
        create_fake_media_runner(),
        create_fake_stt_provider(),
        create_fake_vision_analyzer(),
        create_fake_llm_provider(),
    )


@pytest.fixture()
def client(
    tmp_settings: Settings,
    fake_providers: tuple[MediaRunnerHandle, STTProviderHandle, VisionAnalyzerHandle, LLMProviderHandle],
) -> Iterator[TestClient]:
    runner, stt, vision, llm = fake_providers
    app = create_app(
        tmp_settings,
        media_runner=runner,
        stt_provider=stt,
        vision_analyzer=vision,
        llm_provider=llm,
    )
    with TestClient(app) as tc:
        yield tc
