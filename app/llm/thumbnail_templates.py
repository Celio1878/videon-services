"""Localized 4-angle template strings for offline thumbnail copy fallback."""

from __future__ import annotations

IDEA_TEMPLATES: dict[str, tuple[tuple[str, str], ...]] = {
    "en": (
        ("curiosity", "{title}: Inside Look"),
        ("direct", "{title}"),
        ("editorial", "Breakdown · {title}"),
        ("bold", "{badge} HIGHLIGHTS"),
    ),
    "pt-BR": (
        ("curiosity", "{title}: O Segredo"),
        ("direct", "{title}"),
        ("editorial", "Bastidores · {title}"),
        ("bold", "{badge} INTENSO"),
    ),
    "es": (
        ("curiosity", "{title}: La Clave"),
        ("direct", "{title}"),
        ("editorial", "Detrás de · {title}"),
        ("bold", "{badge} AL MÁXIMO"),
    ),
    "de": (
        ("curiosity", "{title}: Der Schlüssel"),
        ("direct", "{title}"),
        ("editorial", "Einblick · {title}"),
        ("bold", "{badge} PUR"),
    ),
    "zh": (
        ("curiosity", "{title}：关键细节"),
        ("direct", "{title}"),
        ("editorial", "深度解析 · {title}"),
        ("bold", "高能{badge}"),
    ),
    "fr": (
        ("curiosity", "{title} : Le Secret"),
        ("direct", "{title}"),
        ("editorial", "Coulisses · {title}"),
        ("bold", "{badge} INTENSE"),
    ),
    "it": (
        ("curiosity", "{title}: Il Segreto"),
        ("direct", "{title}"),
        ("editorial", "Dietro le quinte · {title}"),
        ("bold", "{badge} AL TOP"),
    ),
}
