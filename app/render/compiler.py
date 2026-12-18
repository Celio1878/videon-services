"""Sanitized FFmpeg filtergraph compiler for 1440p 60fps mastering, 9:16 Shorts, and Linux DNxHR."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.audio.mastering import AudioMasteringConfig, build_voice_master_filter
from app.color.grading import ColorGradeConfig, build_color_filter
from app.core.security import sanitize_ffmpeg_arg, validate_filter_text
from app.ingest.runner import FFmpegCapabilities


@dataclass(frozen=True)
class RenderSpec:
    input_path: Path
    output_path: Path
    archetype: str = "code-screen"
    preset: str = "1440p60"  # 1440p60 | 1080p60 | 9x16_60fps
    burn_ass_path: Path | None = None
    lut_path: Path | None = None
    color: ColorGradeConfig = ColorGradeConfig()
    audio: AudioMasteringConfig = AudioMasteringConfig()


class FFmpegFiltergraphBuilder:
    """Builds strictly `shell=False` validated FFmpeg CLI argument lists."""

    @staticmethod
    def build_master_command(spec: RenderSpec, caps: FFmpegCapabilities) -> list[str]:
        target_w, target_h = (
            (2560, 1440) if spec.preset == "1440p60" else (1080, 1920) if spec.preset == "9x16_60fps" else (1920, 1080)
        )
        scaler = "spline36" if spec.archetype == "code-screen" else "lanczos"

        vf_parts: list[str] = []
        if spec.preset == "9x16_60fps":
            vf_parts.append(f"scale=-2:{target_h}:flags={scaler},crop={target_w}:{target_h}")
        else:
            vf_parts.append(f"scale={target_w}:{target_h}:flags={scaler}")
            # Contrast Adaptive Sharpening preserves crisp monospace code & gameplay edges
            cas_strength = "0.35" if spec.archetype == "code-screen" else "0.25"
            vf_parts.append(f"cas=strength={cas_strength}")

        vf_parts.append("fps=60")
        vf_parts.append(build_color_filter(spec.color, lut_path=spec.lut_path))

        if spec.burn_ass_path is not None:
            vf_parts.append(f"ass='{spec.burn_ass_path.as_posix()}'")

        vf_expr = validate_filter_text(",".join(vf_parts))
        af_expr = build_voice_master_filter(spec.audio)

        if caps.h264_nvenc:
            vcodec_args = [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p6",
                "-rc",
                "vbr",
                "-cq",
                "19",
                "-b:v",
                "28M",
                "-maxrate",
                "35M",
            ]
        else:
            vcodec_args = ["-c:v", "libx264", "-preset", "slow", "-crf", "17"]

        args = [
            "-i",
            str(spec.input_path),
            "-vf",
            vf_expr,
            "-af",
            af_expr,
            *vcodec_args,
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-movflags",
            "+faststart",
            str(spec.output_path),
        ]
        return [sanitize_ffmpeg_arg(a) for a in args]

    @staticmethod
    def build_resolve_linux_dnxhr_command(input_path: Path, output_mov_path: Path) -> list[str]:
        """Build FFmpeg command converting H.264/AAC to DNxHR HQ + PCM16 MOV for Linux DaVinci Resolve (Free)."""
        args = [
            "-i",
            str(input_path),
            "-c:v",
            "dnxhd",
            "-profile:v",
            "dnxhr_hq",
            "-pix_fmt",
            "yuv422p",
            "-c:a",
            "pcm_s16le",
            "-ar",
            "48000",
            str(output_mov_path),
        ]
        return [sanitize_ffmpeg_arg(a) for a in args]
