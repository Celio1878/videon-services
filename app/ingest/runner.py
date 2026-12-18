"""Sanitized FFmpeg/FFprobe subprocess runner behind a mockable Protocol."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from app.core.security import sanitize_ffmpeg_arg, sanitize_ffmpeg_command


@dataclass(frozen=True)
class MediaRunResult:
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class FFmpegCapabilities:
    ffmpeg_available: bool
    ffprobe_available: bool
    h264_nvenc: bool
    hevc_nvenc: bool
    dnxhr: bool
    has_ass_filter: bool = True


class MediaRunner(Protocol):
    """Protocol for executing FFmpeg/FFprobe commands safely (`shell=False`)."""

    async def probe(self, path: str) -> dict[str, Any]: ...
    async def run_ffmpeg(
        self,
        args: list[str],
        timeout_sec: float = 1800.0,
        on_process_start: Callable[[Any], None] | None = None,
        on_process_end: Callable[[Any], None] | None = None,
    ) -> MediaRunResult: ...
    def capabilities(self) -> FFmpegCapabilities: ...


def _resolve_binary(name: str) -> str:
    """Resolve binary across PATH, current venv bin, and ~/.local/bin."""
    found = shutil.which(name)
    if found:
        return found
    candidate_paths = [
        Path(name),
        Path(sys.executable).resolve().parent / name,
        Path.home() / ".local" / "bin" / name,
    ]
    for p in candidate_paths:
        if p.is_file():
            return str(p)
    return name


class SubprocessFFmpegRunner:
    """Production FFmpeg/FFprobe runner invoking binaries strictly with `shell=False`."""

    def __init__(self, ffmpeg_bin: str = "ffmpeg", ffprobe_bin: str = "ffprobe") -> None:
        self._ffmpeg = _resolve_binary(ffmpeg_bin)
        self._ffprobe = _resolve_binary(ffprobe_bin)
        self._cached_caps: FFmpegCapabilities | None = None

    def _probe_nvenc_runtime(self, codec: str) -> bool:
        """Run a 1-frame lavfi encode to confirm driver NVENC API compatibility."""
        try:
            proc = subprocess.run(
                [
                    self._ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=160x120:d=0.05",
                    "-frames:v",
                    "1",
                    "-c:v",
                    codec,
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                text=True,
                shell=False,
                check=False,
                timeout=10,
            )
            return proc.returncode == 0
        except Exception:  # noqa: BLE001
            return False

    def capabilities(self) -> FFmpegCapabilities:
        if self._cached_caps is not None:
            return self._cached_caps
        has_ffmpeg = Path(self._ffmpeg).is_file() or shutil.which(self._ffmpeg) is not None
        has_ffprobe = Path(self._ffprobe).is_file() or shutil.which(self._ffprobe) is not None
        h264_nvenc = False
        hevc_nvenc = False
        dnxhr = False
        has_ass_filter = False
        if has_ffmpeg:
            proc = subprocess.run(
                [self._ffmpeg, "-hide_banner", "-encoders"],
                capture_output=True,
                text=True,
                shell=False,
                check=False,
                timeout=10,
            )
            out = proc.stdout
            h264_nvenc = "h264_nvenc" in out and self._probe_nvenc_runtime("h264_nvenc")
            hevc_nvenc = "hevc_nvenc" in out and self._probe_nvenc_runtime("hevc_nvenc")
            dnxhr = "dnxhd" in out

            flt = subprocess.run(
                [self._ffmpeg, "-hide_banner", "-filters"],
                capture_output=True,
                text=True,
                shell=False,
                check=False,
                timeout=10,
            )
            has_ass_filter = " ass " in flt.stdout
        self._cached_caps = FFmpegCapabilities(
            ffmpeg_available=has_ffmpeg,
            ffprobe_available=has_ffprobe,
            h264_nvenc=h264_nvenc,
            hevc_nvenc=hevc_nvenc,
            dnxhr=dnxhr,
            has_ass_filter=has_ass_filter,
        )
        return self._cached_caps

    async def probe(self, path: str) -> dict[str, Any]:
        safe_path = sanitize_ffmpeg_arg(path)
        proc = await asyncio.create_subprocess_exec(
            self._ffprobe,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            safe_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30.0)
        if proc.returncode != 0:
            raise RuntimeError(f"ffprobe failed ({proc.returncode}): {stderr.decode('utf-8', 'replace')}")
        parsed: dict[str, Any] = json.loads(stdout.decode("utf-8"))
        return parsed

    async def run_ffmpeg(
        self,
        args: list[str],
        timeout_sec: float = 1800.0,
        on_process_start: Callable[[Any], None] | None = None,
        on_process_end: Callable[[Any], None] | None = None,
    ) -> MediaRunResult:
        sanitized = sanitize_ffmpeg_command(args)
        proc = await asyncio.create_subprocess_exec(
            self._ffmpeg,
            "-y",
            "-hide_banner",
            *sanitized,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        if on_process_start is not None:
            on_process_start(proc)
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        finally:
            if on_process_end is not None:
                on_process_end(proc)
        res = MediaRunResult(
            returncode=proc.returncode or 0,
            stdout=stdout.decode("utf-8", "replace"),
            stderr=stderr.decode("utf-8", "replace"),
        )
        if res.returncode != 0:
            err_tail = res.stderr.strip()[-1200:]
            raise RuntimeError(f"ffmpeg exited with {res.returncode}: {err_tail}")
        return res
