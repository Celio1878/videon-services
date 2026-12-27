"""RTX 3070 < 6.8 GB sequential VRAM stage barriers, crash-recovery queue, and Phase 5 AI extras."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.db import create_db_engine, init_db
from app.extras.enhancers import (
    generate_thumbnail_png,
    plan_upscale_strategy,
    run_frame_interpolation_stage,
    run_webcam_matting_stage,
    synthesize_adr_voiceover_stage,
)
from app.jobs.queue import create_durable_job_queue, create_job_event_bus
from app.jobs.vram import create_vram_stage_manager


@pytest.mark.asyncio
async def test_vram_stage_manager_serializes_and_enforces_budget() -> None:
    vram = create_vram_stage_manager(max_vram_gb=6.8)
    with pytest.raises(MemoryError):
        async with vram.stage("too_big", estimated_vram_gb=7.5):
            pass

    order: list[str] = []

    async def _worker(name: str) -> None:
        async with vram.stage(name, estimated_vram_gb=3.0):
            order.append(f"{name}_start")
            await asyncio.sleep(0.01)
            order.append(f"{name}_end")

    await asyncio.gather(_worker("s1"), _worker("s2"))
    # Strict sequential execution: s1 must finish before s2 starts
    assert order == ["s1_start", "s1_end", "s2_start", "s2_end"]
    assert all(h.unloaded for h in vram.history)


@pytest.mark.asyncio
async def test_phase5_extras_and_codescreen_sr_bypass(tmp_path: Path) -> None:
    # code-screen forces text-safe Lanczos+CAS even when Real-ESRGAN is requested
    cs = plan_upscale_strategy(archetype="code-screen", requested_upscaler="real_esrgan")
    assert cs.backend == "lanczos_cas" and cs.bypass_reason is not None

    gm = plan_upscale_strategy(archetype="gaming", requested_upscaler="real_esrgan")
    assert gm.backend == "real_esrgan"

    gm_1080 = plan_upscale_strategy(archetype="gaming", requested_upscaler="real_esrgan", target_preset="1080p60")
    assert gm_1080.backend == "lanczos_cas" and gm_1080.bypass_reason is not None

    vram = create_vram_stage_manager(max_vram_gb=6.8)
    assert await run_frame_interpolation_stage(vram, source_fps=30.0, enabled=True) == 60
    assert await run_webcam_matting_stage(vram, mode="cutout") == "cutout"

    thumb = generate_thumbnail_png(out_path=tmp_path / "thumb.png", title="VideOn 1440p60", archetype="gaming")
    assert thumb.exists() and thumb.stat().st_size > 500

    from tests.fakes import create_fake_tts_router

    adr = await synthesize_adr_voiceover_stage(
        vram,
        language="en",
        text="Welcome to VideOn",
        out_wav_path=tmp_path / "adr.wav",
        tts_router=create_fake_tts_router(),
    )
    assert adr is not None and adr.exists()


def test_durable_job_queue_crash_recovery_and_ws(client: TestClient, tmp_settings: Settings) -> None:
    tmp_settings.data_dir.mkdir(parents=True, exist_ok=True)
    engine = create_db_engine(tmp_settings)
    init_db(engine)
    from sqlmodel import Session

    from app.models.schema import Project, RenderJob

    with Session(engine) as s:
        s.add(Project(id="proj-1", name="CrashTest", archetype="code-screen"))
        s.commit()

    q = create_durable_job_queue(engine, create_job_event_bus())
    job = q.create_job("proj-1", "direct")
    # Simulate crash while running
    with Session(engine) as s:
        row = s.get(RenderJob, job.id)
        assert row is not None
        row.status = "running"
        s.add(row)
        s.commit()

    recovered = q.recover_interrupted_jobs()
    assert recovered == 1

    with client.websocket_connect("/ws/jobs") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "connected"


@pytest.mark.asyncio
async def test_job_queue_start_stage_and_cancellation(tmp_settings: Settings) -> None:
    from sqlmodel import Session

    from app.jobs.queue import JobCancelledError
    from app.models.schema import Project

    tmp_settings.data_dir.mkdir(parents=True, exist_ok=True)
    engine = create_db_engine(tmp_settings)
    init_db(engine)
    with Session(engine) as s:
        s.add(Project(id="proj-cancel", name="CancelTest", archetype="gym-workout"))
        s.commit()

    q = create_durable_job_queue(engine, create_job_event_bus())
    job = q.create_job("proj-cancel", "direct")

    async def _runner() -> dict[str, object]:
        await q.start_stage(job.id, stage_name="stt_bilingual", progress_pct=10.0, vram_used_gb=1.4)
        q.cancel_job(job.id)
        if q.is_cancelled(job.id):
            raise JobCancelledError()
        return {"ok": True}

    done = await q.run_job(job.id, _runner)
    assert done.status == "cancelled"
    assert done.current_stage == "cancelled"
