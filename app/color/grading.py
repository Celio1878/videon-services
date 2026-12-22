"""Bundled .cube 3D LUT presets and BT.709 FFmpeg color filter builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.core.security import escape_ffmpeg_filter_path, validate_filter_text

LUT_PRESETS: dict[str, tuple[float, float, float]] = {
    "neutral_clean": (1.0, 1.0, 1.0),
    "warm_talking_head": (1.06, 1.0, 0.94),
    "gaming_punch": (1.04, 1.03, 1.02),
    "crisp_screen": (0.99, 1.0, 1.02),
    "gym_grit": (1.05, 1.01, 0.96),
    "react_pop": (1.05, 1.02, 1.03),
    "stage_warm": (1.07, 1.01, 0.92),
    "bench_crisp": (0.98, 1.02, 1.04),
}


@dataclass(frozen=True)
class ColorGradeConfig:
    lut_name: str = "neutral_clean"
    exposure: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    temperature: float = 0.0


def ensure_cube_lut_file(lut_dir: Path, lut_name: str) -> Path:
    """Write a deterministic 3D .cube LUT file (size 2x2x2 valid Cube format) if missing."""
    lut_dir.mkdir(parents=True, exist_ok=True)
    safe_name = lut_name if lut_name in LUT_PRESETS else "neutral_clean"
    out_path = lut_dir / f"{safe_name}.cube"
    if out_path.exists():
        return out_path
    r_mul, g_mul, b_mul = LUT_PRESETS[safe_name]
    lines = [f'TITLE "{safe_name}"', "LUT_3D_SIZE 2", "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0"]
    for b in (0.0, 1.0):
        for g in (0.0, 1.0):
            for r in (0.0, 1.0):
                lines.append(f"{min(1.0, r * r_mul):.6f} {min(1.0, g * g_mul):.6f} {min(1.0, b * b_mul):.6f}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def build_color_filter(cfg: ColorGradeConfig, *, lut_path: Path | None = None) -> str:
    """Build sanitized FFmpeg eq + optional lut3d + colorbalance filter string."""
    parts: list[str] = []
    if lut_path is not None:
        parts.append(f"lut3d='{escape_ffmpeg_filter_path(lut_path)}'")
    brightness = max(-0.5, min(0.5, cfg.exposure * 0.25))
    contrast = max(0.5, min(2.0, cfg.contrast))
    saturation = max(0.0, min(2.0, cfg.saturation))
    parts.append(f"eq=brightness={brightness:.3f}:contrast={contrast:.3f}:saturation={saturation:.3f}")
    if abs(cfg.temperature) > 0.01:
        t = max(-0.3, min(0.3, cfg.temperature * 0.15))
        parts.append(f"colorbalance=rs={t:.3f}:bs={-t:.3f}")
    return validate_filter_text(",".join(parts))
