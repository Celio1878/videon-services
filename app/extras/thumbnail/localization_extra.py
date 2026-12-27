"""Localized thumbnail chrome strings (CJK & Romance languages: zh, fr, it)."""

from __future__ import annotations

from typing import Any

LOCALIZED_THUMB_STRINGS_EXTRA: dict[str, dict[str, Any]] = {
    "zh": {
        "studio_tag": "VIDEON 工作室",
        "vod_tag": "录像 60帧",
        "local_tag": "本地 AI",
        "fallback_headline": "VideOn 工作室",
        "master_label": "母带",
        "archetype_badges": {
            "gaming": "游戏高光",
            "code-screen": "编程实录",
            "talking-head": "口播分享",
            "idea-pitch": "核心观点",
            "gym-workout": "健身训练",
            "react": "反应解说",
            "music": "现场音乐",
            "maintenance": "维修指南",
        },
    },
    "fr": {
        "studio_tag": "STUDIO VIDEON",
        "vod_tag": "VOD 60FPS",
        "local_tag": "IA LOCALE",
        "fallback_headline": "Studio VideOn",
        "master_label": "Master",
        "archetype_badges": {
            "gaming": "GAMING",
            "code-screen": "CODE",
            "talking-head": "DISCUSSION",
            "idea-pitch": "IDÉE",
            "gym-workout": "ENTRAÎNEMENT",
            "react": "RÉACTION",
            "music": "EN DIRECT",
            "maintenance": "RÉPARATION",
        },
    },
    "it": {
        "studio_tag": "STUDIO VIDEON",
        "vod_tag": "VOD 60FPS",
        "local_tag": "IA LOCALE",
        "fallback_headline": "Studio VideOn",
        "master_label": "Master",
        "archetype_badges": {
            "gaming": "GAMING",
            "code-screen": "CODICE",
            "talking-head": "DISCORSO",
            "idea-pitch": "IDEA",
            "gym-workout": "ALLENAMENTO",
            "react": "REACTION",
            "music": "DAL VIVO",
            "maintenance": "RIPARAZIONE",
        },
    },
}
