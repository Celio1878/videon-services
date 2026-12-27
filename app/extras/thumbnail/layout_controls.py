"""Declarative thumbnail text layout options and safe-zone geometry helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TextPositionLiteral = Literal["auto", "bottom", "top", "center"]
TextAlignLiteral = Literal["auto", "left", "center", "right"]


@dataclass(frozen=True, slots=True)
class ThumbnailLayoutOptions:
    """User-adjustable text position, horizontal alignment, and scrim contrast."""

    text_position: TextPositionLiteral = "auto"
    text_align: TextAlignLiteral = "auto"
    scrim_strength: float = 1.0


def clamp_scrim_strength(strength: float) -> float:
    """Clamp scrim multiplier into [0.0, 1.6]."""
    return max(0.0, min(1.6, float(strength)))


def scale_scrim_alpha(base_alpha: int, strength: float) -> int:
    """Scale scrim alpha by strength without overflowing [0, 255]."""
    return max(0, min(255, int(round(base_alpha * clamp_scrim_strength(strength)))))


def resolve_position(requested: TextPositionLiteral, default: Literal["bottom", "top", "center"]) -> str:
    """Resolve `auto` text position to a concrete vertical anchor."""
    return default if requested == "auto" else requested


def resolve_align(requested: TextAlignLiteral, default: Literal["left", "center", "right"]) -> str:
    """Resolve `auto` text alignment to a concrete horizontal anchor."""
    return default if requested == "auto" else requested


def resolve_block_y(
    position: str,
    *,
    h: int,
    block_h: int,
    top_y: int,
    bottom_y: int,
) -> int:
    """Compute top Y coordinate for a text block given vertical anchor and bounds."""
    if position == "top":
        return max(top_y, min(bottom_y - block_h, top_y))
    if position == "center":
        mid = (h - block_h) // 2
        return max(top_y, min(bottom_y - block_h, mid))
    return max(top_y, bottom_y - block_h)


def resolve_line_x(align: str, *, left_x: int, box_w: int, line_w: float) -> int:
    """Compute starting X coordinate for a single text line inside a box."""
    if align == "center":
        return int(round(left_x + (box_w - line_w) * 0.5))
    if align == "right":
        return int(round(left_x + box_w - line_w))
    return int(left_x)


def effective_text_box_w(
    w: int,
    margin: int,
    *,
    platform: str,
    position: str,
    align: str,
) -> int:
    """Reserve extra right-hand margin on YouTube bottom-anchored text for duration pill."""
    full_w = max(120, w - margin * 2)
    if platform == "youtube" and position == "bottom" and align == "left":
        return max(120, int(full_w * 0.86))
    return full_w
