"""Audio mastering filtergraph builder and DeepFilterNet adapter."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.security import validate_complex_filtergraph, validate_filter_text


@dataclass(frozen=True)
class AudioMasteringConfig:
    denoise_enabled: bool = True
    lufs_target: float = -14.0
    true_peak_db: float = -1.0
    game_ducking_db: float = -10.0


def build_voice_master_filter(cfg: AudioMasteringConfig) -> str:
    """Build FFmpeg vocal mastering chain (80Hz HPF -> presence EQ -> compressor -> EBU R128 -14 LUFS)."""
    lufs = max(-24.0, min(-9.0, cfg.lufs_target))
    tp = max(-3.0, min(-0.5, cfg.true_peak_db))
    chain = (
        "highpass=f=80,"
        "equalizer=f=3200:t=q:w=1.2:g=2.5,"
        "acompressor=threshold=-18dB:ratio=3:attack=10:release=120,"
        f"loudnorm=I={lufs}:TP={tp}:LRA=11"
    )
    return validate_filter_text(chain)


def build_sidechain_ducking_filter(cfg: AudioMasteringConfig) -> str:
    """Build FFmpeg sidechaincompress filtergraph ducking game/BGM under commentary mic."""
    ratio = max(2.0, min(12.0, abs(cfg.game_ducking_db) * 0.6))
    expr = (
        f"[1:a]asplit=2[mic_sc][mic_mix];"
        f"[0:a][mic_sc]sidechaincompress=threshold=0.03:ratio={ratio:.1f}:attack=25:release=250[ducked];"
        f"[ducked][mic_mix]amix=inputs=2:duration=first:normalize=0"
    )
    return validate_complex_filtergraph(expr)


def deepfilternet_available() -> bool:
    """Return True if optional DeepFilterNet package is installed."""
    try:
        import df  # noqa: F401

        return True
    except ImportError:
        return False
