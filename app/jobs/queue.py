"""Durable SQLite-backed job queue with checkpoint resume, cancellation, and WebSocket pub/sub."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from fastapi import WebSocket
from sqlalchemy.engine import Engine
from sqlmodel import Session, select

from app.models.schema import PipelineStageCheckpoint, RenderJob


class JobEventBus:
    """In-memory WebSocket broadcast hub for `/ws/jobs` live progress updates."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._connections.discard(ws)

    async def publish(self, event: dict[str, Any]) -> None:
        stale: list[WebSocket] = []
        for ws in list(self._connections):
            try:
                await ws.send_json(event)
            except Exception:  # noqa: BLE001
                stale.append(ws)
        for ws in stale:
            self.disconnect(ws)


class DurableJobQueue:
    """Manages RenderJob lifecycle, PipelineStageCheckpoint persistence, and crash recovery."""

    def __init__(self, engine: Engine, bus: JobEventBus) -> None:
        self._engine = engine
        self._bus = bus
        self._cancelled: set[str] = set()

    def recover_interrupted_jobs(self) -> int:
        """Mark interrupted `running` jobs from a previous crash as `queued` for checkpoint resume."""
        with Session(self._engine) as session:
            running = list(session.exec(select(RenderJob).where(RenderJob.status == "running")).all())
            for job in running:
                job.status = "queued"
                job.current_stage = "resuming_from_checkpoint"
                job.updated_at = datetime.now(tz=UTC)
                session.add(job)
            session.commit()
            return len(running)

    def create_job(self, project_id: str, job_type: str) -> RenderJob:
        with Session(self._engine) as session:
            job = RenderJob(project_id=project_id, job_type=job_type, status="queued", current_stage="queued")
            session.add(job)
            session.commit()
            session.refresh(job)
            return job

    def cancel_job(self, job_id: str) -> RenderJob | None:
        self._cancelled.add(job_id)
        with Session(self._engine) as session:
            job = session.get(RenderJob, job_id)
            if not job:
                return None
            job.status = "cancelled"
            job.updated_at = datetime.now(tz=UTC)
            session.add(job)
            session.commit()
            session.refresh(job)
            return job

    def is_cancelled(self, job_id: str) -> bool:
        return job_id in self._cancelled

    def get_completed_stages(self, job_id: str) -> dict[str, dict[str, Any]]:
        with Session(self._engine) as session:
            rows = list(
                session.exec(
                    select(PipelineStageCheckpoint).where(
                        PipelineStageCheckpoint.job_id == job_id,
                        PipelineStageCheckpoint.status == "completed",
                    )
                ).all()
            )
            return {r.stage_name: json.loads(r.output_json) for r in rows}

    async def record_stage(
        self,
        job_id: str,
        *,
        stage_name: str,
        progress_pct: float,
        vram_used_gb: float,
        output: dict[str, Any],
    ) -> None:
        with Session(self._engine) as session:
            job = session.get(RenderJob, job_id)
            if job:
                job.status = "running"
                job.current_stage = stage_name
                job.progress_pct = progress_pct
                job.peak_vram_gb = max(job.peak_vram_gb, vram_used_gb)
                job.updated_at = datetime.now(tz=UTC)
                session.add(job)
            session.add(
                PipelineStageCheckpoint(
                    job_id=job_id,
                    stage_name=stage_name,
                    status="completed",
                    output_json=json.dumps(output),
                    vram_used_gb=vram_used_gb,
                )
            )
            session.commit()
        await self._bus.publish(
            {
                "job_id": job_id,
                "stage": stage_name,
                "progress_pct": progress_pct,
                "vram_used_gb": vram_used_gb,
                "status": "running",
            }
        )

    async def run_job(
        self,
        job_id: str,
        runner_fn: Callable[[], Awaitable[dict[str, Any]]],
    ) -> RenderJob:
        with Session(self._engine) as session:
            job = session.get(RenderJob, job_id)
            if not job:
                raise KeyError(f"Job not found: {job_id}")
            job.status = "running"
            job.updated_at = datetime.now(tz=UTC)
            session.add(job)
            session.commit()

        try:
            result = await runner_fn()
            with Session(self._engine) as session:
                job = session.get(RenderJob, job_id)
                assert job is not None
                if self.is_cancelled(job_id):
                    job.status = "cancelled"
                else:
                    job.status = "completed"
                    job.progress_pct = 100.0
                    job.current_stage = "done"
                    job.result_json = json.dumps(result)
                job.updated_at = datetime.now(tz=UTC)
                session.add(job)
                session.commit()
                session.refresh(job)
                await self._bus.publish(
                    {
                        "job_id": job_id,
                        "stage": job.current_stage,
                        "progress_pct": job.progress_pct,
                        "status": job.status,
                    }
                )
                return job
        except asyncio.CancelledError:
            self.cancel_job(job_id)
            raise
        except Exception as exc:  # noqa: BLE001
            with Session(self._engine) as session:
                job = session.get(RenderJob, job_id)
                assert job is not None
                job.status = "failed"
                job.error_message = str(exc)
                job.updated_at = datetime.now(tz=UTC)
                session.add(job)
                session.commit()
                session.refresh(job)
                await self._bus.publish({"job_id": job_id, "status": "failed", "error": str(exc)})
                return job
