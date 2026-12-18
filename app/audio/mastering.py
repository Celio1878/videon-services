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


def build_gym_sfx_bed_filter(cfg: AudioMasteringConfig) -> str:
    """Filter floor rumble, tame barbell clanks, and master gym SFX bed to target LUFS."""
    lufs = max(-24.0, min(-9.0, cfg.lufs_target))
    tp = max(-3.0, min(-0.5, cfg.true_peak_db))
    chain = (
        "highpass=f=100,"
        "lowpass=f=12000,"
        "acompressor=threshold=-16dB:ratio=4:attack=5:release=100,"
        f"loudnorm=I={lufs}:TP={tp}:LRA=11"
    )
    return validate_filter_text(chain)


def build_gym_bgm_mix_chains(
    cfg: AudioMasteringConfig,
    *,
    sfx_pad: str,
    bgm_pad: str,
    out_pad: str,
    has_narration: bool = False,
) -> list[str]:
    """Mix attenuated gym SFX bed (-12 dB default) with looped BGM, ducking BGM if narration exists."""
    sfx_gain = max(-24.0, min(0.0, cfg.game_ducking_db))
    lufs = max(-24.0, min(-9.0, cfg.lufs_target))
    tp = max(-3.0, min(-0.5, cfg.true_peak_db))

    if has_narration:
        chains = [
            f"{sfx_pad}highpass=f=100,lowpass=f=12000,acompressor=threshold=-16dB:ratio=4:attack=5:release=100,"
            f"asplit=2[gym_sc][gym_vox]",
            f"{bgm_pad}aformat=sample_rates=48000:channel_layouts=stereo,volume=-2.0dB[gym_bgm_raw]",
            "[gym_bgm_raw][gym_sc]sidechaincompress=threshold=0.03:ratio=4.0:attack=25:release=250[gym_bgm]",
            f"[gym_vox][gym_bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,"
            f"loudnorm=I={lufs}:TP={tp}:LRA=11{out_pad}",
        ]
    else:
        chains = [
            f"{sfx_pad}highpass=f=100,lowpass=f=12000,acompressor=threshold=-16dB:ratio=4:attack=5:release=100,"
            f"volume={sfx_gain:.1f}dB[gym_sfx]",
            f"{bgm_pad}aformat=sample_rates=48000:channel_layouts=stereo,volume=-2.0dB[gym_bgm]",
            f"[gym_sfx][gym_bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,"
            f"loudnorm=I={lufs}:TP={tp}:LRA=11{out_pad}",
        ]
    validate_complex_filtergraph(";".join(chains))
    return chains


def deepfilternet_available() -> bool:
    """Return True if optional DeepFilterNet package is installed."""
    try:
        import df  # noqa: F401

        return True
    except ImportError:
        return False
