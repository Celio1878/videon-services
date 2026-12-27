"""Unit tests for English-leak detection, auto-repair pass, pixel-fit typography & 8 styles."""

from __future__ import annotations

import httpx
import pytest
from PIL import Image, ImageDraw

from app.core.config import Settings
from app.extras.thumbnail.layout_controls import ThumbnailLayoutOptions
from app.extras.thumbnail.text_fit import fit_text_block, format_display_case
from app.extras.thumbnails import THUMBNAIL_STYLES, composite_social_thumbnail
from app.llm.ollama import create_ollama_director_provider
from app.llm.thumbnail_copy import looks_english_copy


def test_english_leak_detector_and_pixel_fit_typography() -> None:
    assert looks_english_copy("How to Build Your Best Local Video Studio", "New Guide with AI", "pt-BR") is True
    assert looks_english_copy("Como Editar Vídeos Sem Nuvem", "Guia Completo de IA Local", "pt-BR") is False
    assert looks_english_copy("English Headline Only", "English Subtitle", "zh") is True
    assert looks_english_copy("本地视频剪辑实战", "完全离线运行", "zh") is False
    assert looks_english_copy("How to Build", "Guide", "en") is False
    assert format_display_case("本地视频", uppercase=True, language="zh") == "本地视频"

    canvas = Image.new("RGB", (640, 360), (10, 12, 20))
    draw = ImageDraw.Draw(canvas)
    _font, lines, lh = fit_text_block(
        draw,
        "Como Otimizar Sua Edição de Vídeo em Português com Qualidade Máxima",
        family="condensed",
        max_width_px=520,
        max_height_px=130,
        max_size=72,
        min_size=20,
        max_lines=2,
        language="pt-BR",
        uppercase=True,
    )
    assert 1 <= len(lines) <= 2 and lh * len(lines) <= 135

    for sid in THUMBNAIL_STYLES:
        out = composite_social_thumbnail(
            canvas,
            headline="Treino Pesado",
            subheadline="Sem Nuvem",
            badge="TREINO",
            platform="youtube",
            style=sid,
            theme_id="gym_grit",
            language="pt-BR",
            layout=ThumbnailLayoutOptions("top", "center", 1.2),
        )
        assert out.size == (1280, 720)


@pytest.mark.asyncio
async def test_ollama_plan_thumbnail_triggers_english_leak_repair() -> None:
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "llama3.1:latest"}]})
        calls.append(req.content.decode("utf-8"))
        if len(calls) == 1:
            body = '{"headline":"How to Build Your Best Video","subheadline":"With Local Studio","badge":"NEW"}'
            return httpx.Response(200, json={"response": body})
        fixed = '{"pt-BR":{"headline":"Como Criar Seu Vídeo","subheadline":"Com Estúdio Local","badge":"NOVO"}}'
        return httpx.Response(200, json={"response": fixed})

    client = httpx.AsyncClient(base_url="http://ollama.local", transport=httpx.MockTransport(handler))
    provider = create_ollama_director_provider(Settings(_env_file=None), client=client)
    res = await provider.plan_thumbnail(
        archetype="code-screen", project_name="Demo", transcript_text="", user_prompt="", language="pt-BR"
    )
    await provider.aclose()
    assert len(calls) == 2
    assert res["headline"] == "Como Criar Seu Vídeo"
    assert res["badge"] == "NOVO"
