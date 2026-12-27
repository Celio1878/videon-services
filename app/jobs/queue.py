"""Durable SQLite-backed job queue with checkpoint resume, cancellation, and WebSocket pub/sub."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from fastapi import WebSocket
from sqlalchemy.engine import Engine
from sqlmodel import Session, select

from app.models.schema import PipelineStageCheckpoint, RenderJob


class JobCancelledError(Exception):
    """Raised when an active job is cancelled between pipeline stages."""


class StartStageFn(Protocol):
    async def __call__(
        self,
        job_id: str,
        *,
        stage_name: str,
        progress_pct: float,
        vram_used_gb: float = 0.0,
    ) -> None: ...


class RecordStageFn(Protocol):
    async def __call__(
        self,
        job_id: str,
        *,
        stage_name: str,
        progress_pct: float,
        vram_used_gb: float,
        output: dict[str, Any],
    ) -> None: ...


@dataclass(frozen=True)
class JobEventBusHandle:
    """Zero-method handle for the in-memory WebSocket broadcast hub."""

    connect: Callable[[WebSocket], Awaitable[None]]
    disconnect: Callable[[WebSocket], None]
    publish: Callable[[dict[str, Any]], Awaitable[None]]


@dataclass(frozen=True)
class DurableJobQueueHandle:
    """Zero-method handle managing RenderJob lifecycle, checkpoints, and crash recovery."""

    recover_interrupted_jobs: Callable[[], int]
    create_job: Callable[[str, str], RenderJob]
    register_process: Callable[[str, Any], None]
    unregister_process: Callable[[str, Any], None]
    cancel_job: Callable[[str], RenderJob | None]
    is_cancelled: Callable[[str], bool]
    get_completed_stages: Callable[[str], dict[str, dict[str, Any]]]
    start_stage: StartStageFn
    record_stage: RecordStageFn
    run_job: Callable[[str, Callable[[], Awaitable[dict[str, Any]]]], Awaitable[RenderJob]]


def create_job_event_bus() -> JobEventBusHandle:
    """Create an in-memory WebSocket broadcast hub for `/ws/jobs` live progress updates."""
    connections: set[WebSocket] = set()

    async def connect(ws: WebSocket) -> None:
        await ws.accept()
        connections.add(ws)

    def disconnect(ws: WebSocket) -> None:
        connections.discard(ws)

    async def publish(event: dict[str, Any]) -> None:
        stale: list[WebSocket] = []
        for ws in list(connections):
            try:
                await ws.send_json(event)
            except Exception:  # noqa: BLE001
                stale.append(ws)
        for ws in stale:
            disconnect(ws)

    return JobEventBusHandle(connect=connect, disconnect=disconnect, publish=publish)


def create_durable_job_queue(engine: Engine, bus: JobEventBusHandle) -> DurableJobQueueHandle:
    """Create a SQLite-backed durable job queue with checkpoint resume and cancellation."""
    cancelled: set[str] = set()
    active_procs: dict[str, set[Any]] = {}

    def recover_interrupted_jobs() -> int:
        with Session(engine) as session:
            running = list(session.exec(select(RenderJob).where(RenderJob.status == "running")).all())
            for job in running:
                job.status = "queued"
                job.current_stage = "resuming_from_checkpoint"
                job.updated_at = datetime.now(tz=UTC)
                session.add(job)
            session.commit()
            return len(running)

    def create_job(project_id: str, job_type: str) -> RenderJob:
        with Session(engine) as session:
            job = RenderJob(project_id=project_id, job_type=job_type, status="queued", current_stage="queued")
            session.add(job)
            session.commit()
            session.refresh(job)
            return job

    def register_process(job_id: str, proc: Any) -> None:
        active_procs.setdefault(job_id, set()).add(proc)

    def unregister_process(job_id: str, proc: Any) -> None:
        procs = active_procs.get(job_id)
        if not procs:
            return
        procs.discard(proc)
        if not procs:
            active_procs.pop(job_id, None)

    def cancel_job(job_id: str) -> RenderJob | None:
        cancelled.add(job_id)
        for proc in list(active_procs.get(job_id, ())):
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
        with Session(engine) as session:
            job = session.get(RenderJob, job_id)
            if not job:
                return None
            job.status = "cancelled"
            job.updated_at = datetime.now(tz=UTC)
            session.add(job)
            session.commit()
            session.refresh(job)
            return job

    def is_cancelled(job_id: str) -> bool:
        return job_id in cancelled

    def get_completed_stages(job_id: str) -> dict[str, dict[str, Any]]:
        with Session(engine) as session:
            rows = list(
                session.exec(
                    select(PipelineStageCheckpoint).where(
                        PipelineStageCheckpoint.job_id == job_id,
                        PipelineStageCheckpoint.status == "completed",
                    )
                ).all()
            )
            return {r.stage_name: json.loads(r.output_json) for r in rows}

    async def start_stage(
        job_id: str,
        *,
        stage_name: str,
        progress_pct: float,
        vram_used_gb: float = 0.0,
    ) -> None:
        project_id = ""
        job_type = ""
        with Session(engine) as session:
            job = session.get(RenderJob, job_id)
            if job:
                project_id = job.project_id
                job_type = job.job_type
                job.status = "running"
                job.current_stage = stage_name
                job.progress_pct = progress_pct
                job.peak_vram_gb = max(job.peak_vram_gb, vram_used_gb)
                job.updated_at = datetime.now(tz=UTC)
                session.add(job)
                session.commit()
        await bus.publish(
            {
                "job_id": job_id,
                "project_id": project_id,
                "job_type": job_type,
                "stage": stage_name,
                "phase": "running",
                "progress_pct": progress_pct,
                "vram_used_gb": vram_used_gb,
                "status": "running",
            }
        )

    async def record_stage(
        job_id: str,
        *,
        stage_name: str,
        progress_pct: float,
        vram_used_gb: float,
        output: dict[str, Any],
    ) -> None:
        project_id = ""
        job_type = ""
        with Session(engine) as session:
            job = session.get(RenderJob, job_id)
            if job:
                project_id = job.project_id
                job_type = job.job_type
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
        await bus.publish(
            {
                "job_id": job_id,
                "project_id": project_id,
                "job_type": job_type,
                "stage": stage_name,
                "phase": "completed",
                "progress_pct": progress_pct,
                "vram_used_gb": vram_used_gb,
                "status": "running",
            }
        )

    async def run_job(
        job_id: str,
        runner_fn: Callable[[], Awaitable[dict[str, Any]]],
    ) -> RenderJob:
        with Session(engine) as session:
            job = session.get(RenderJob, job_id)
            if not job:
                raise KeyError(f"Job not found: {job_id}")
            project_id = job.project_id
            job_type = job.job_type
            job.status = "running"
            job.current_stage = "starting"
            job.progress_pct = 2.0
            job.updated_at = datetime.now(tz=UTC)
            session.add(job)
            session.commit()

        await bus.publish(
            {
                "job_id": job_id,
                "project_id": project_id,
                "job_type": job_type,
                "stage": "starting",
                "phase": "running",
                "progress_pct": 2.0,
                "vram_used_gb": 0.0,
                "status": "running",
            }
        )

        try:
            result = await runner_fn()
            with Session(engine) as session:
                job = session.get(RenderJob, job_id)
                assert job is not None
                if is_cancelled(job_id):
                    job.status = "cancelled"
                    job.current_stage = "cancelled"
                else:
                    job.status = "completed"
                    job.progress_pct = 100.0
                    job.current_stage = "done"
                    job.result_json = json.dumps(result)
                job.updated_at = datetime.now(tz=UTC)
                session.add(job)
                session.commit()
                session.refresh(job)
                await bus.publish(
                    {
                        "job_id": job_id,
                        "project_id": job.project_id,
                        "job_type": job.job_type,
                        "stage": job.current_stage,
                        "phase": "completed",
                        "progress_pct": job.progress_pct,
                        "status": job.status,
                    }
                )
                return job
        except JobCancelledError:
            with Session(engine) as session:
                job = session.get(RenderJob, job_id)
                assert job is not None
                job.status = "cancelled"
                job.current_stage = "cancelled"
                job.updated_at = datetime.now(tz=UTC)
                session.add(job)
                session.commit()
                session.refresh(job)
                await bus.publish(
                    {
                        "job_id": job_id,
                        "project_id": job.project_id,
                        "job_type": job.job_type,
                        "stage": "cancelled",
                        "progress_pct": job.progress_pct,
                        "status": "cancelled",
                    }
                )
                return job
        except asyncio.CancelledError:
            cancel_job(job_id)
            raise
        except Exception as exc:  # noqa: BLE001
            with Session(engine) as session:
                job = session.get(RenderJob, job_id)
                assert job is not None
                job.status = "failed"
                job.error_message = str(exc)
                job.updated_at = datetime.now(tz=UTC)
                session.add(job)
                session.commit()
                session.refresh(job)
                await bus.publish(
                    {
                        "job_id": job_id,
                        "project_id": job.project_id,
                        "job_type": job.job_type,
                        "status": "failed",
                        "error": str(exc),
                    }
                )
                return job

    return DurableJobQueueHandle(
        recover_interrupted_jobs=recover_interrupted_jobs,
        create_job=create_job,
        register_process=register_process,
        unregister_process=unregister_process,
        cancel_job=cancel_job,
        is_cancelled=is_cancelled,
        get_completed_stages=get_completed_stages,
        start_stage=start_stage,
        record_stage=record_stage,
        run_job=run_job,
    )
