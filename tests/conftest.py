"""Shared pytest fixtures for VideOn tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from tests.fakes import FakeLLMProvider, FakeMediaRunner, FakeSTTProvider, FakeVisionAnalyzer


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
def fake_providers() -> tuple[FakeMediaRunner, FakeSTTProvider, FakeVisionAnalyzer, FakeLLMProvider]:
    return FakeMediaRunner(), FakeSTTProvider(), FakeVisionAnalyzer(), FakeLLMProvider()


@pytest.fixture()
def client(
    tmp_settings: Settings,
    fake_providers: tuple[FakeMediaRunner, FakeSTTProvider, FakeVisionAnalyzer, FakeLLMProvider],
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
