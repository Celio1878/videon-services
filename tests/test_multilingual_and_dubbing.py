"""Tests for 8-language pipeline, CJK typography, workout set renaming, dubbing mix modes & custom export deletion."""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image

from alembic import command
from app.core.config import Settings
from app.core.db import create_db_engine, init_db
from app.core.languages import (
    SUPPORTED_LANGUAGE_CODES,
    format_set_title,
    format_step_title,
    get_language_spec,
    humanize_media_stem,
    normalize_language_code,
    to_whisper_language,
)
from app.extras.thumbnails import composite_social_thumbnail
from app.graphics.renderer import build_ass_subtitles, remap_cues_to_clips, render_overlay_card_assets
from app.graphics.typography import resolve_cjk_font_face, wrap_text_multilingual
from app.jobs.vram import create_vram_stage_manager
from app.main import create_app
from app.models.schema import CaptionCue, OverlayElement, TimelineClip
from app.recipes.director import build_subtitle_files
from app.stt.provider import build_initial_prompt
from app.tts.dubbing import synthesize_synced_dub_track
from app.tts.providers import create_tts_router
from tests.fakes import (
    create_fake_llm_provider,
    create_fake_media_runner,
    create_fake_stt_provider,
    create_fake_tts_router,
    create_fake_vision_analyzer,
)


def test_language_registry_normalization_and_helpers() -> None:
    assert set(SUPPORTED_LANGUAGE_CODES) == {"en", "pt-BR", "es", "de", "zh", "fr", "it"}
    assert normalize_language_code("pt") == "pt-BR"
    assert normalize_language_code("zh-CN") == "zh"
    assert normalize_language_code("de-DE") == "de"
    assert normalize_language_code("es-MX") == "es"
    assert normalize_language_code("fr-FR") == "fr"
    assert normalize_language_code("it-IT") == "it"
    assert to_whisper_language("auto") is None
    assert to_whisper_language("pt-BR") == "pt"
    assert to_whisper_language("zh") == "zh"
    assert to_whisper_language("de") == "de"
    assert get_language_spec("zh").ass_font_name == "Noto Sans CJK SC"
    assert get_language_spec("pt-BR").piper_voice_relpath == "pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx"
    assert format_set_title(1, "pt-BR") == "SÉRIE 01"
    assert format_set_title(2, "de") == "SATZ 02"
    assert format_set_title(3, "zh") == "第 03 组"
    assert format_step_title(1, "es") == "PASO 01"
    assert humanize_media_stem("crucifixo_maquina_1") == "Crucifixo Maquina 1"
    assert humanize_media_stem("rdl_heavy_pr") == "RDL Heavy PR"
    assert "Deutsch" in build_initial_prompt("de", ["FastAPI"])
    assert "简体中文" in build_initial_prompt("zh", ["Docker"])


def test_uv_lock_excludes_deepfilterlib_and_download_verifies_voices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock_path = Path(__file__).resolve().parents[1] / "uv.lock"
    assert "deepfilterlib" not in lock_path.read_text(encoding="utf-8")

    from app.tts import models as tts_models

    # Pretend Piper binary exists and snapshot_download returned without matching pt-BR file
    piper_bin = tmp_path / "bin" / "piper" / "piper"
    piper_bin.parent.mkdir(parents=True, exist_ok=True)
    piper_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(tts_models, "download_piper_binary", lambda _target: piper_bin)
    import sys
    import types

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(snapshot_download=lambda **_kwargs: str(tmp_path)),
    )

    s = Settings(
        data_dir=tmp_path,
        hf_home=tmp_path / "hf",
        media_roots=[tmp_path],
        scratch_dir=tmp_path / "s",
        export_dir=tmp_path / "e",
    )
    with pytest.raises(RuntimeError, match="matched 0 files for: pt-BR"):
        tts_models.download_piper_models(s, ["pt-BR"])


def test_cjk_typography_ass_overlay_and_thumbnail(tmp_path: Path) -> None:
    zh_face = resolve_cjk_font_face("SC", True)
    # On this Linux host NotoSansCJK-Bold.ttc is installed; verify SC face resolves cleanly if present
    if Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc").is_file():
        assert zh_face is not None

    wrapped = wrap_text_multilingual(
        "今天我们用本地开源人工智能编辑高清视频，完全不需要云端费用！", max_units=18, max_lines=3
    )
    assert len(wrapped) >= 2
    assert all(not line.startswith(("，", "。", "！")) for line in wrapped)

    cues = [
        CaptionCue(
            project_id="p1",
            language="zh",
            start_ms=0,
            end_ms=2000,
            text="你好世界",
            translations_json=json.dumps({"en": "Hello world", "de": "Hallo Welt"}, ensure_ascii=False),
            words_json=json.dumps(
                [{"text": "你好", "start_ms": 0, "end_ms": 900}, {"text": "世界", "start_ms": 900, "end_ms": 2000}],
                ensure_ascii=False,
            ),
        )
    ]
    # remap_cues_to_clips must preserve translations_json
    clips = [
        TimelineClip(revision_id="r1", media_asset_id="a1", source_in_ms=0, source_out_ms=3000, timeline_start_ms=0)
    ]
    remapped = remap_cues_to_clips(cues, clips)
    assert json.loads(remapped[0].translations_json)["de"] == "Hallo Welt"

    ass_zh = build_ass_subtitles(remapped, width=1920, height=1080, language="zh")
    assert "Noto Sans CJK SC" in ass_zh
    assert "{\\k90}你好{\\k110}世界" in ass_zh  # no artificial ASCII space between CJK tokens

    subs = build_subtitle_files(remapped, languages=["zh", "en", "de"])
    assert "你好世界" in subs["zh"]["srt"]
    assert "Hallo Welt" in subs["de"]["vtt"]

    ov = OverlayElement(
        revision_id="r1",
        kind="lower-third",
        start_ms=0,
        end_ms=3000,
        title="SET 01",
        payload_json=json.dumps({"body": "Crucifixo Maquina 1"}),
        translations_json=json.dumps({"zh": {"title": "第 01 组", "body": "蝴蝶机夹胸 1"}}, ensure_ascii=False),
    )
    svg_p, png_p = render_overlay_card_assets(
        ov, out_dir=tmp_path, canvas_width=1920, canvas_height=1080, language="zh"
    )
    assert "第 01 组" in svg_p.read_text(encoding="utf-8")
    assert png_p.is_file() and png_p.stat().st_size > 500

    thumb = composite_social_thumbnail(
        Image.new("RGB", (1280, 720), (20, 24, 34)),
        headline="本地AI视频剪辑实战",
        subheadline="支持中文、德语、葡萄牙语",
        badge="新视频",
        platform="youtube",
        style="youtube_bold_impact",
        language="zh",
    )
    assert thumb.size == (1280, 720)


def test_alembic_0005_and_init_db_additive_migration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.config import get_settings

    db_file = tmp_path / "migrate.db"
    monkeypatch.setenv("VIDEON_DB_URL", f"sqlite:///{db_file}")
    get_settings.cache_clear()
    try:
        cfg = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
        cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_file}")
        command.upgrade(cfg, "head")
        with sqlite3.connect(db_file) as conn:
            proj_cols = {r[1] for r in conn.execute("PRAGMA table_info(project)").fetchall()}
            cue_cols = {r[1] for r in conn.execute("PRAGMA table_info(captioncue)").fetchall()}
            ov_cols = {r[1] for r in conn.execute("PRAGMA table_info(overlayelement)").fetchall()}
        assert {"target_languages_json", "director_metadata_json"}.issubset(proj_cols)
        assert "translations_json" in cue_cols
        assert "translations_json" in ov_cols

        command.downgrade(cfg, "0004_cut_decision_media_asset")
    finally:
        get_settings.cache_clear()

    # init_db should also idempotently add columns on pre-0005 SQLite DBs
    s = Settings(
        data_dir=tmp_path,
        media_roots=[tmp_path],
        scratch_dir=tmp_path / "s",
        export_dir=tmp_path / "e",
        db_url=f"sqlite:///{db_file}",
    )
    init_db(create_db_engine(s))
    with sqlite3.connect(db_file) as conn:
        proj_cols2 = {r[1] for r in conn.execute("PRAGMA table_info(project)").fetchall()}
    assert "target_languages_json" in proj_cols2


def test_api_languages_translate_cue_edit_and_workout_set_rename(tmp_settings: Settings) -> None:
    fake_tts = create_fake_tts_router()
    app = create_app(
        tmp_settings,
        media_runner=create_fake_media_runner(),
        stt_provider=create_fake_stt_provider(),
        vision_analyzer=create_fake_vision_analyzer(),
        llm_provider=create_fake_llm_provider(),
        tts_router=fake_tts,
    )
    client = TestClient(app)

    langs = client.get("/api/languages").json()
    assert len(langs) == 7
    assert {item["code"] for item in langs} == set(SUPPORTED_LANGUAGE_CODES)

    ready = client.get("/health/ready").json()
    assert "tts_languages" in ready and ready["tts_languages"]["de"] == "piper"

    src = tmp_settings.media_roots[0] / "crucifixo_maquina_1.MOV"
    src.write_bytes(b"mov-bytes")
    proj = client.post(
        "/api/projects",
        json={
            "name": "Chest Day",
            "archetype": "gym-workout",
            "primary_language": "pt-BR",
            "target_languages": ["en", "de", "zh"],
        },
    ).json()
    pid = proj["id"]
    assert proj["target_languages"] == ["en", "de", "zh"]

    client.post(f"/api/projects/{pid}/scan", json={"paths": [str(src)]})
    dir_job = client.post(
        f"/api/projects/{pid}/direct", json={"archetype": "gym-workout", "language_hint": "pt-BR"}
    ).json()
    assert dir_job["status"] == "completed"

    tl = client.get(f"/api/projects/{pid}/timeline").json()
    assert tl["overlays"]
    ov0 = tl["overlays"][0]
    assert ov0["title"] == "SÉRIE 01"
    assert json.loads(ov0["payload_json"])["body"] == "Crucifixo Maquina 1"

    # Rename workout set title & exercise body non-destructively (base + German translation)
    upd = client.post(
        f"/api/projects/{pid}/timeline/edit",
        json={
            "action": "update_overlay",
            "overlay_id": ov0["id"],
            "overlay_title": "SÉRIE 01 · AQUECIMENTO",
            "overlay_body": "Crucifixo Máquina 4x12",
        },
    )
    assert upd.status_code == 200
    tl2 = client.get(f"/api/projects/{pid}/timeline").json()
    ov_renamed = tl2["overlays"][0]
    assert ov_renamed["title"] == "SÉRIE 01 · AQUECIMENTO"
    assert json.loads(ov_renamed["payload_json"])["body"] == "Crucifixo Máquina 4x12"

    # Undo restores original set title
    client.post(f"/api/projects/{pid}/timeline/undo")
    tl_undo = client.get(f"/api/projects/{pid}/timeline").json()
    assert tl_undo["overlays"][0]["title"] == "SÉRIE 01"

    # On-demand translation endpoint + inline cue edit
    tr_job = client.post(
        f"/api/projects/{pid}/translate", json={"target_languages": ["es", "fr"], "overwrite": True}
    ).json()
    assert tr_job["status"] == "completed"
    tl3 = client.get(f"/api/projects/{pid}/timeline").json()
    assert tl3["cues"]
    cue0 = tl3["cues"][0]
    assert "es" in json.loads(cue0["translations_json"])

    patched = client.patch(
        f"/api/projects/{pid}/cues/{cue0['id']}",
        json={"language": "es", "text": "Hoy probamos FastAPI con NVENC"},
    )
    assert patched.status_code == 200
    assert json.loads(patched.json()["translations_json"])["es"] == "Hoy probamos FastAPI con NVENC"


def test_tts_fail_fast_when_missing(tmp_settings: Settings) -> None:
    missing_router = create_tts_router(tmp_settings)
    # In test temp dirs no Piper binary or Kokoro package is guaranteed
    if missing_router.readiness()["de"] == "missing":
        with pytest.raises(RuntimeError, match="videon models --download --lang de"):
            missing_router.resolve_engine("de")

    app = create_app(
        tmp_settings,
        media_runner=create_fake_media_runner(),
        stt_provider=create_fake_stt_provider(),
        vision_analyzer=create_fake_vision_analyzer(),
        llm_provider=create_fake_llm_provider(),
        tts_router=create_fake_tts_router(ready_map={c: "missing" for c in SUPPORTED_LANGUAGE_CODES}),
    )
    client = TestClient(app)
    src = tmp_settings.media_roots[0] / "vid.mp4"
    src.write_bytes(b"mp4")
    pid = client.post("/api/projects", json={"name": "FailFast", "archetype": "code-screen"}).json()["id"]
    client.post(f"/api/projects/{pid}/scan", json={"paths": [str(src)]})
    client.post(f"/api/projects/{pid}/direct", json={"archetype": "code-screen"})
    client.patch(f"/api/projects/{pid}/postprod", json={"adr_dub_language": "de", "adr_dub_mode": "replace_voice"})
    resp = client.post(f"/api/projects/{pid}/export", json={"preset": "1080p60", "include_shorts": False})
    assert resp.status_code == 400
    assert "videon models --download --lang de" in resp.json()["detail"]


def test_delete_project_removes_custom_export_folder_and_preserves_shared_files(tmp_settings: Settings) -> None:
    app = create_app(
        tmp_settings,
        media_runner=create_fake_media_runner(),
        stt_provider=create_fake_stt_provider(),
        vision_analyzer=create_fake_vision_analyzer(),
        llm_provider=create_fake_llm_provider(),
        tts_router=create_fake_tts_router(),
    )
    client = TestClient(app)

    src = tmp_settings.media_roots[0] / "original_chest.MOV"
    src.write_bytes(b"keep-original")

    # 1. Dedicated custom export folder (like .../data/exports/chest) should be fully deleted
    pid1 = client.post("/api/projects", json={"name": "Chest", "archetype": "gym-workout"}).json()["id"]
    client.post(f"/api/projects/{pid1}/scan", json={"paths": [str(src)]})
    client.post(f"/api/projects/{pid1}/direct", json={"archetype": "gym-workout"})
    custom_dir = tmp_settings.export_dir / "chest"
    exp1 = client.post(
        f"/api/projects/{pid1}/export", json={"output_dir": str(custom_dir), "include_shorts": False}
    ).json()
    assert exp1["status"] == "completed"
    assert (custom_dir / "manifest.sha256.json").is_file()

    # Project listing reports tracked export_dirs
    listed = next(p for p in client.get("/api/projects").json() if p["id"] == pid1)
    assert str(custom_dir.resolve()) in listed["export_dirs"]

    del1 = client.delete(f"/api/projects/{pid1}?delete_exports=true").json()
    assert del1["deleted_exports_dir"] is True
    assert str(custom_dir.resolve()) in del1["deleted_export_paths"]
    assert not custom_dir.exists()
    assert src.exists() and src.read_bytes() == b"keep-original"

    # 2. Shared custom folder with an unrelated file: remove VideOn artifacts, KEEP unrelated file & source
    pid2 = client.post("/api/projects", json={"name": "Shared", "archetype": "code-screen"}).json()["id"]
    client.post(f"/api/projects/{pid2}/scan", json={"paths": [str(src)]})
    client.post(f"/api/projects/{pid2}/direct", json={"archetype": "code-screen"})
    shared_dir = tmp_settings.export_dir / "shared_folder"
    shared_dir.mkdir(parents=True, exist_ok=True)
    unrelated = shared_dir / "my_notes.txt"
    unrelated.write_text("do not delete", encoding="utf-8")
    exp2 = client.post(
        f"/api/projects/{pid2}/export", json={"output_dir": str(shared_dir), "include_shorts": False}
    ).json()
    assert exp2["status"] == "completed"

    del2 = client.delete(f"/api/projects/{pid2}?delete_exports=true").json()
    assert del2["deleted_exports_dir"] is True
    assert shared_dir.is_dir()
    assert unrelated.exists() and unrelated.read_text(encoding="utf-8") == "do not delete"
    assert not (shared_dir / "metadata.json").exists()
    assert not (shared_dir / "manifest.sha256.json").exists()
    assert src.exists()


@pytest.mark.media
@pytest.mark.asyncio
async def test_real_ffmpeg_dubbing_mix_modes_and_multitrack_tags(tmp_path: Path) -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg/ffprobe not available")

    sample_mp4 = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x180:rate=30:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(sample_mp4),
        ],
        check=True,
        capture_output=True,
    )
    settings = Settings(
        data_dir=tmp_path / "data",
        media_roots=[tmp_path],
        scratch_dir=tmp_path / "scratch",
        export_dir=tmp_path / "exports",
    )
    fake_tts = create_fake_tts_router(duration_sec=0.5)
    vram = create_vram_stage_manager()
    cues = [CaptionCue(project_id="p1", language="en", start_ms=100, end_ms=900, text="Hello")]
    dub_wav = await synthesize_synced_dub_track(
        vram=vram,
        tts_router=fake_tts,
        runner=None,
        cues=cues,
        language="de",
        total_duration_ms=2000,
        out_wav_path=tmp_path / "dub_de.wav",
    )
    assert dub_wav.is_file() and dub_wav.stat().st_size > 1000

    app = create_app(
        settings,
        stt_provider=create_fake_stt_provider(),
        vision_analyzer=create_fake_vision_analyzer(),
        llm_provider=create_fake_llm_provider(),
        tts_router=fake_tts,
    )
    client = TestClient(app)
    pid = client.post(
        "/api/projects",
        json={
            "name": "MultiTrack",
            "archetype": "code-screen",
            "primary_language": "en",
            "target_languages": ["de", "es"],
        },
    ).json()["id"]
    client.post(f"/api/projects/{pid}/scan", json={"paths": [str(sample_mp4)]})
    client.post(f"/api/projects/{pid}/direct", json={"archetype": "code-screen", "language_hint": "en"})
    client.patch(f"/api/projects/{pid}/postprod", json={"adr_dub_language": "de", "adr_dub_mode": "multi_track"})
    exp = client.post(
        f"/api/projects/{pid}/export",
        json={"preset": "1080p60", "include_shorts": False, "dub_languages": ["de", "es"], "export_languages": ["zh"]},
    ).json()
    assert exp["status"] == "completed", exp.get("error_message")

    out_dir = Path(exp["result"]["delivery_dir"])
    master_mp4 = out_dir / "longform_1080p60.mp4"
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index:stream_tags=language",
            "-of",
            "json",
            str(master_mp4),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(probe.stdout)["streams"]
    assert len(streams) == 3  # original + de + es
    lang_tags = [s.get("tags", {}).get("language") for s in streams]
    assert ("deu" in lang_tags or "ger" in lang_tags) and "spa" in lang_tags
    assert (out_dir / "localized" / "zh" / "longform_1080p60_zh.mp4").is_file()
    assert (out_dir / "localized" / "zh" / "thumb_zh.png").is_file()
