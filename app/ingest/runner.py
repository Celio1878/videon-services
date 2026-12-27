"""Sanitized FFmpeg/FFprobe subprocess runner behind a functional Protocol & closure factory."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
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
    has_hdr_tonemap: bool = False
    has_vidstab: bool = False
    nvenc_detail: str | None = None


class RunFFmpegFn(Protocol):
    async def __call__(
        self,
        args: list[str],
        timeout_sec: float = 1800.0,
        on_process_start: Callable[[Any], None] | None = None,
        on_process_end: Callable[[Any], None] | None = None,
    ) -> MediaRunResult: ...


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


@dataclass(frozen=True)
class MediaRunnerHandle:
    """Zero-method handle exposing closure-backed FFmpeg/FFprobe runner functions."""

    probe: Callable[[str], Awaitable[dict[str, Any]]]
    run_ffmpeg: RunFFmpegFn
    capabilities: Callable[[], FFmpegCapabilities]
    commands: list[list[str]] = field(default_factory=list)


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


def _probe_nvenc_runtime(ffmpeg_bin: str, codec: str) -> tuple[bool, str | None]:
    """Run a 1-frame lavfi encode to confirm driver NVENC API compatibility and capture reason on failure."""
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "warning",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x144:d=0.05",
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
        if proc.returncode == 0:
            return True, None
        detail = next(
            (line.strip() for line in proc.stderr.splitlines() if "driver" in line.lower() or "nvenc" in line.lower()),
            proc.stderr.strip()[:220] or f"{codec} failed ({proc.returncode})",
        )
        return False, detail
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)[:220]


def create_subprocess_ffmpeg_runner(
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> MediaRunnerHandle:
    """Create a production FFmpeg/FFprobe runner invoking binaries strictly with `shell=False`."""
    ffmpeg = _resolve_binary(ffmpeg_bin)
    ffprobe = _resolve_binary(ffprobe_bin)
    cached_caps: list[FFmpegCapabilities] = []

    def capabilities() -> FFmpegCapabilities:
        if cached_caps:
            return cached_caps[0]
        has_ffmpeg = Path(ffmpeg).is_file() or shutil.which(ffmpeg) is not None
        has_ffprobe = Path(ffprobe).is_file() or shutil.which(ffprobe) is not None
        h264_nvenc = False
        hevc_nvenc = False
        dnxhr = False
        has_ass_filter = False
        has_hdr_tonemap = False
        has_vidstab = False
        nvenc_detail: str | None = None
        if has_ffmpeg:
            proc = subprocess.run(
                [ffmpeg, "-hide_banner", "-encoders"],
                capture_output=True,
                text=True,
                shell=False,
                check=False,
                timeout=10,
            )
            out = proc.stdout
            if "h264_nvenc" in out:
                h264_nvenc, nvenc_detail = _probe_nvenc_runtime(ffmpeg, "h264_nvenc")
            if "hevc_nvenc" in out:
                hevc_nvenc, hevc_err = _probe_nvenc_runtime(ffmpeg, "hevc_nvenc")
                if not nvenc_detail and not hevc_nvenc:
                    nvenc_detail = hevc_err
            dnxhr = "dnxhd" in out

            flt = subprocess.run(
                [ffmpeg, "-hide_banner", "-filters"],
                capture_output=True,
                text=True,
                shell=False,
                check=False,
                timeout=10,
            )
            has_ass_filter = " ass " in flt.stdout
            has_hdr_tonemap = " zscale " in flt.stdout and " tonemap " in flt.stdout
            has_vidstab = " vidstabdetect " in flt.stdout and " vidstabtransform " in flt.stdout
        caps = FFmpegCapabilities(
            ffmpeg_available=has_ffmpeg,
            ffprobe_available=has_ffprobe,
            h264_nvenc=h264_nvenc,
            hevc_nvenc=hevc_nvenc,
            dnxhr=dnxhr,
            has_ass_filter=has_ass_filter,
            has_hdr_tonemap=has_hdr_tonemap,
            has_vidstab=has_vidstab,
            nvenc_detail=nvenc_detail,
        )
        cached_caps.append(caps)
        return caps

    async def probe(path: str) -> dict[str, Any]:
        safe_path = sanitize_ffmpeg_arg(path)
        proc = await asyncio.create_subprocess_exec(
            ffprobe,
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
        args: list[str],
        timeout_sec: float = 1800.0,
        on_process_start: Callable[[Any], None] | None = None,
        on_process_end: Callable[[Any], None] | None = None,
    ) -> MediaRunResult:
        sanitized = sanitize_ffmpeg_command(args)
        proc = await asyncio.create_subprocess_exec(
            ffmpeg,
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
        except TimeoutError as exc:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
            raise RuntimeError(f"ffmpeg timed out after {timeout_sec:.0f}s (cmd={sanitized[:6]})") from exc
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

    return MediaRunnerHandle(probe=probe, run_ffmpeg=run_ffmpeg, capabilities=capabilities)
