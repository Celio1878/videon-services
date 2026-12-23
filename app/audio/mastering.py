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
    bgm_volume_db: float = -4.0


def build_atempo_filter(speed: float) -> str:
    """Build chained pitch-preserved FFmpeg `atempo` filters for any speed in [0.5, 4.0]."""
    s = max(0.5, min(4.0, float(speed)))
    if abs(s - 1.0) < 0.01:
        return ""
    parts: list[str] = []
    rem = s
    while rem > 2.0:
        parts.append("atempo=2.000")
        rem /= 2.0
    while rem < 0.5:
        parts.append("atempo=0.500")
        rem /= 0.5
    if abs(rem - 1.0) >= 0.005 or not parts:
        parts.append(f"atempo={rem:.3f}")
    return ",".join(parts)


def build_voice_master_filter(cfg: AudioMasteringConfig) -> str:
    """Build FFmpeg vocal mastering chain (optional afftdn+adeclick -> 80Hz HPF -> EQ -> comp -> EBU R128)."""
    lufs = max(-24.0, min(-9.0, cfg.lufs_target))
    tp = max(-3.0, min(-0.5, cfg.true_peak_db))
    denoise_prefix = "afftdn=nf=-25:tn=1,adeclick," if cfg.denoise_enabled else ""
    chain = (
        f"{denoise_prefix}"
        "highpass=f=80,"
        "equalizer=f=3200:t=q:w=1.2:g=2.5,"
        "acompressor=threshold=-18dB:ratio=3:attack=10:release=120,"
        f"loudnorm=I={lufs}:TP={tp}:LRA=11"
    )
    return validate_filter_text(chain)


def build_music_master_filter(cfg: AudioMasteringConfig) -> str:
    """Full-spectrum music mastering (guitar/singing/drums/instruments): ZERO afftdn, 30Hz HPF, limiter, EBU R128."""
    lufs = max(-24.0, min(-9.0, cfg.lufs_target))
    tp = max(-3.0, min(-0.5, cfg.true_peak_db))
    chain = f"highpass=f=30,alimiter=limit=0.95:attack=5:release=50,loudnorm=I={lufs}:TP={tp}:LRA=13"
    return validate_filter_text(chain)


def build_workbench_master_filter(cfg: AudioMasteringConfig) -> str:
    """Speech-clear technical workbench mastering (tames PC fan/fume extractor hum)."""
    lufs = max(-24.0, min(-9.0, cfg.lufs_target))
    tp = max(-3.0, min(-0.5, cfg.true_peak_db))
    denoise_prefix = "afftdn=nf=-22:tn=1,adeclick," if cfg.denoise_enabled else ""
    chain = (
        f"{denoise_prefix}"
        "highpass=f=90,"
        "equalizer=f=3000:t=q:w=1.2:g=2.0,"
        "acompressor=threshold=-18dB:ratio=3:attack=8:release=120,"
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
    """Filter floor rumble, tame barbell clanks, optionally declick, and master gym SFX bed to target LUFS."""
    lufs = max(-24.0, min(-9.0, cfg.lufs_target))
    tp = max(-3.0, min(-0.5, cfg.true_peak_db))
    prefix = "adeclick," if cfg.denoise_enabled else ""
    chain = (
        f"{prefix}highpass=f=100,"
        "lowpass=f=12000,"
        "acompressor=threshold=-16dB:ratio=4:attack=5:release=100,"
        f"loudnorm=I={lufs}:TP={tp}:LRA=11"
    )
    return validate_filter_text(chain)


def build_master_audio_filter(cfg: AudioMasteringConfig, audio_profile: str = "voice") -> str:
    """Dispatch the canonical FFmpeg audio mastering chain for the given recipe audio_profile."""
    if audio_profile == "gym_sfx":
        return build_gym_sfx_bed_filter(cfg)
    if audio_profile == "music_instrument":
        return build_music_master_filter(cfg)
    if audio_profile == "workbench_hybrid":
        return build_workbench_master_filter(cfg)
    return build_voice_master_filter(cfg)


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
    bgm_vol = max(-24.0, min(0.0, cfg.bgm_volume_db))
    lufs = max(-24.0, min(-9.0, cfg.lufs_target))
    tp = max(-3.0, min(-0.5, cfg.true_peak_db))
    declick = "adeclick," if cfg.denoise_enabled else ""

    if has_narration:
        chains = [
            f"{sfx_pad}{declick}highpass=f=100,lowpass=f=12000,acompressor=threshold=-16dB:ratio=4:attack=5:release=100,"
            f"asplit=2[gym_sc][gym_vox]",
            f"{bgm_pad}aformat=sample_rates=48000:channel_layouts=stereo,volume={bgm_vol:.1f}dB[gym_bgm_raw]",
            "[gym_bgm_raw][gym_sc]sidechaincompress=threshold=0.03:ratio=4.0:attack=25:release=250[gym_bgm]",
            f"[gym_vox][gym_bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,"
            f"loudnorm=I={lufs}:TP={tp}:LRA=11{out_pad}",
        ]
    else:
        chains = [
            f"{sfx_pad}{declick}highpass=f=100,lowpass=f=12000,acompressor=threshold=-16dB:ratio=4:attack=5:release=100,"
            f"volume={sfx_gain:.1f}dB[gym_sfx]",
            f"{bgm_pad}aformat=sample_rates=48000:channel_layouts=stereo,volume={bgm_vol:.1f}dB[gym_bgm]",
            f"[gym_sfx][gym_bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,"
            f"loudnorm=I={lufs}:TP={tp}:LRA=11{out_pad}",
        ]
    validate_complex_filtergraph(";".join(chains))
    return chains


def build_bgm_mix_chains(
    cfg: AudioMasteringConfig,
    *,
    main_pad: str,
    bgm_pad: str,
    out_pad: str,
    audio_profile: str = "voice",
    has_narration: bool = False,
) -> list[str]:
    """Mix main audio with BGM across ALL recipes honoring `bgm_volume_db` and narration ducking."""
    if audio_profile == "gym_sfx":
        return build_gym_bgm_mix_chains(
            cfg,
            sfx_pad=main_pad,
            bgm_pad=bgm_pad,
            out_pad=out_pad,
            has_narration=has_narration,
        )

    bgm_vol = max(-24.0, min(0.0, cfg.bgm_volume_db))
    master_flt = build_master_audio_filter(cfg, audio_profile)

    if audio_profile == "music_instrument":
        # Clean backing-track blend with zero sidechain pumping
        chains = [
            f"{bgm_pad}aformat=sample_rates=48000:channel_layouts=stereo,volume={bgm_vol:.1f}dB[mus_bgm]",
            f"{main_pad}[mus_bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,{master_flt}{out_pad}",
        ]
    elif has_narration:
        ratio = max(2.0, min(10.0, abs(cfg.game_ducking_db) * 0.4))
        chains = [
            f"{main_pad}asplit=2[vox_sc][vox_mix]",
            f"{bgm_pad}aformat=sample_rates=48000:channel_layouts=stereo,volume={bgm_vol:.1f}dB[bgm_raw]",
            f"[bgm_raw][vox_sc]sidechaincompress=threshold=0.03:ratio={ratio:.1f}:attack=25:release=250[bgm_ducked]",
            f"[vox_mix][bgm_ducked]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,{master_flt}{out_pad}",
        ]
    else:
        chains = [
            f"{bgm_pad}aformat=sample_rates=48000:channel_layouts=stereo,volume={bgm_vol:.1f}dB[bgm_lvl]",
            f"{main_pad}[bgm_lvl]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,{master_flt}{out_pad}",
        ]
    validate_complex_filtergraph(";".join(chains))
    return chains


def build_dub_replace_chains(
    cfg: AudioMasteringConfig,
    *,
    dub_pad: str,
    bgm_pad: str | None,
    out_pad: str,
    audio_profile: str = "voice",
) -> list[str]:
    """Master a dubbed voice track, optionally mixing sidechain-ducked BGM underneath."""
    master_flt = build_master_audio_filter(cfg, audio_profile)
    if bgm_pad is None:
        return [f"{dub_pad}aformat=sample_rates=48000:channel_layouts=stereo,{master_flt}{out_pad}"]
    bgm_vol = max(-24.0, min(0.0, cfg.bgm_volume_db))
    ratio = max(2.0, min(10.0, abs(cfg.game_ducking_db) * 0.4))
    chains = [
        f"{dub_pad}aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[dub_sc][dub_mix]",
        f"{bgm_pad}aformat=sample_rates=48000:channel_layouts=stereo,volume={bgm_vol:.1f}dB[dub_bgm_raw]",
        f"[dub_bgm_raw][dub_sc]sidechaincompress=threshold=0.03:ratio={ratio:.1f}:attack=25:release=250[dub_bgm_duck]",
        f"[dub_mix][dub_bgm_duck]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,{master_flt}{out_pad}",
    ]
    validate_complex_filtergraph(";".join(chains))
    return chains


def build_dub_voiceover_duck_chains(
    cfg: AudioMasteringConfig,
    *,
    orig_pad: str,
    dub_pad: str,
    out_pad: str,
    audio_profile: str = "voice",
) -> list[str]:
    """Duck original audio by -18 dB underneath the synthesized dub track and normalize to target LUFS."""
    master_flt = build_master_audio_filter(cfg, audio_profile)
    chains = [
        f"{dub_pad}aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[vo_sc][vo_mix]",
        f"{orig_pad}aformat=sample_rates=48000:channel_layouts=stereo,volume=-18.0dB[orig_bed]",
        "[orig_bed][vo_sc]sidechaincompress=threshold=0.03:ratio=4.0:attack=25:release=250[orig_ducked]",
        f"[vo_mix][orig_ducked]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,{master_flt}{out_pad}",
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
