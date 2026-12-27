"""RTX 3070 8 GB VRAM Sequential Stage Manager (< 6.8 GB peak) built as closure functions."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class StageTelemetry:
    stage_name: str
    estimated_vram_gb: float
    unloaded: bool = False


class StageContextFn(Protocol):
    def __call__(
        self,
        stage_name: str,
        *,
        estimated_vram_gb: float,
        unload_cb: Callable[[], Awaitable[None]] | None = None,
    ) -> AbstractAsyncContextManager[None]: ...


@dataclass
class VRAMStageHandle:
    """Zero-method handle exposing serialized VRAM stage runner and telemetry."""

    max_vram_gb: float
    stage: StageContextFn
    active_stage: str | None = None
    peak_vram_gb: float = 0.0
    history: list[StageTelemetry] = field(default_factory=list)


def clear_torch_cache() -> None:
    """Flush CUDA cache if torch is already imported and CUDA is active (never cold-imports torch)."""
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def create_vram_stage_manager(max_vram_gb: float = 6.8) -> VRAMStageHandle:
    """Create a serialized GPU stage manager with explicit unload barriers in try/finally."""
    lock = asyncio.Lock()
    handle_box: list[VRAMStageHandle] = []

    @asynccontextmanager
    async def _stage(
        stage_name: str,
        *,
        estimated_vram_gb: float,
        unload_cb: Callable[[], Awaitable[None]] | None = None,
    ) -> AsyncIterator[None]:
        handle = handle_box[0]
        if estimated_vram_gb > handle.max_vram_gb:
            raise MemoryError(
                f"Stage '{stage_name}' budget {estimated_vram_gb:.2f} GB exceeds {handle.max_vram_gb:.2f} GB"
            )
        async with lock:
            handle.active_stage = stage_name
            handle.peak_vram_gb = max(handle.peak_vram_gb, estimated_vram_gb)
            tel = StageTelemetry(stage_name=stage_name, estimated_vram_gb=estimated_vram_gb)
            handle.history.append(tel)
            try:
                yield
            finally:
                try:
                    if unload_cb is not None:
                        await unload_cb()
                    clear_torch_cache()
                    tel.unloaded = True
                finally:
                    handle.active_stage = None

    handle = VRAMStageHandle(max_vram_gb=max_vram_gb, stage=_stage)
    handle_box.append(handle)
    return handle
