"""RTX 3070 8 GB VRAM Sequential Stage Manager (< 6.8 GB peak) with explicit unload barriers."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field


@dataclass
class StageTelemetry:
    stage_name: str
    estimated_vram_gb: float
    unloaded: bool = False


@dataclass
class RTX3070VRAMStageManager:
    """Serializes all GPU stages behind an asyncio.Lock and runs unload barriers in try/finally."""

    max_vram_gb: float = 6.8
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    active_stage: str | None = None
    peak_vram_gb: float = 0.0
    history: list[StageTelemetry] = field(default_factory=list)

    @asynccontextmanager
    async def stage(
        self,
        stage_name: str,
        *,
        estimated_vram_gb: float,
        unload_cb: Callable[[], Awaitable[None]] | None = None,
    ) -> AsyncIterator[None]:
        if estimated_vram_gb > self.max_vram_gb:
            raise MemoryError(
                f"Stage '{stage_name}' budget {estimated_vram_gb:.2f} GB exceeds {self.max_vram_gb:.2f} GB"
            )
        async with self._lock:
            self.active_stage = stage_name
            self.peak_vram_gb = max(self.peak_vram_gb, estimated_vram_gb)
            tel = StageTelemetry(stage_name=stage_name, estimated_vram_gb=estimated_vram_gb)
            self.history.append(tel)
            try:
                yield
            finally:
                try:
                    if unload_cb is not None:
                        await unload_cb()
                    self._clear_torch_cache()
                    tel.unloaded = True
                finally:
                    self.active_stage = None

    @staticmethod
    def _clear_torch_cache() -> None:
        torch = sys.modules.get("torch")
        if torch is None:
            return
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
