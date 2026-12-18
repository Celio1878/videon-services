"""Sanitized FFmpeg/FFprobe subprocess runner behind a mockable Protocol."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any, Protocol

from app.core.security import sanitize_ffmpeg_arg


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


class MediaRunner(Protocol):
    """Protocol for executing FFmpeg/FFprobe commands safely (`shell=False`)."""

    async def probe(self, path: str) -> dict[str, Any]: ...
    async def run_ffmpeg(self, args: list[str], timeout_sec: float = 1800.0) -> MediaRunResult: ...
    def capabilities(self) -> FFmpegCapabilities: ...


class SubprocessFFmpegRunner:
    """Production FFmpeg/FFprobe runner invoking binaries strictly with `shell=False`."""

    def __init__(self, ffmpeg_bin: str = "ffmpeg", ffprobe_bin: str = "ffprobe") -> None:
        self._ffmpeg = shutil.which(ffmpeg_bin) or ffmpeg_bin
        self._ffprobe = shutil.which(ffprobe_bin) or ffprobe_bin

    def capabilities(self) -> FFmpegCapabilities:
        has_ffmpeg = shutil.which(self._ffmpeg) is not None
        has_ffprobe = shutil.which(self._ffprobe) is not None
        h264_nvenc = False
        hevc_nvenc = False
        dnxhr = False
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
            h264_nvenc = "h264_nvenc" in out
            hevc_nvenc = "hevc_nvenc" in out
            dnxhr = "dnxhd" in out
        return FFmpegCapabilities(
            ffmpeg_available=has_ffmpeg,
            ffprobe_available=has_ffprobe,
            h264_nvenc=h264_nvenc,
            hevc_nvenc=hevc_nvenc,
            dnxhr=dnxhr,
        )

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

    async def run_ffmpeg(self, args: list[str], timeout_sec: float = 1800.0) -> MediaRunResult:
        sanitized = [sanitize_ffmpeg_arg(a) for a in args]
        proc = await asyncio.create_subprocess_exec(
            self._ffmpeg,
            "-y",
            "-hide_banner",
            *sanitized,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        res = MediaRunResult(
            returncode=proc.returncode or 0,
            stdout=stdout.decode("utf-8", "replace"),
            stderr=stderr.decode("utf-8", "replace"),
        )
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg exited with {res.returncode}: {res.stderr[-400:]}")
        return res
