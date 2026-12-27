"""Zero-method render context shared by all 8 social thumbnail style renderers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PIL import Image

from app.extras.thumbnail.layout_controls import ThumbnailLayoutOptions


@dataclass(frozen=True, slots=True)
class StyleRenderContext:
    base_img: Image.Image | None
    secondary_img: Image.Image | None
    w: int
    h: int
    u: float
    is_tall: bool
    margin: int
    theme: Any
    plat_id: str
    plat_aspect: str
    headline: str
    subheadline: str
    badge: str
    handle: str
    loc: dict[str, Any]
    enhance: bool
    overlay_text: bool
    language: str
    layout: ThumbnailLayoutOptions
