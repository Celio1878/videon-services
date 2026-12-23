"""Sanitized FFmpeg filtergraph compiler for 1080p/1440p 60fps mastering, dual-cam PiP, 9:16 Shorts & DNxHR."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.audio.mastering import (
    AudioMasteringConfig,
    build_atempo_filter,
    build_bgm_mix_chains,
    build_dub_replace_chains,
    build_dub_voiceover_duck_chains,
    build_master_audio_filter,
)
from app.color.grading import ColorGradeConfig, build_color_filter
from app.core.languages import get_language_spec
from app.core.security import (
    escape_ffmpeg_filter_path,
    sanitize_ffmpeg_command,
    validate_complex_filtergraph,
    validate_filter_text,
)
from app.ingest.runner import FFmpegCapabilities
from app.recipes.registry import get_recipe_spec


@dataclass(frozen=True)
class ClipSegmentSpec:
    source_in_ms: int
    source_out_ms: int
    zoom_scale: float = 1.0
    zoom_center_x: float = 0.5
    zoom_center_y: float = 0.5
    speed: float = 1.0
    transition_type: str = "cut"  # cut | crossfade | fadeblack
    crossfade_ms: int = 20
    source_path: Path | None = None
    source_width: int = 0
    source_height: int = 0
    has_audio: bool = True
    audio_track_count: int = 1
    is_hdr: bool = False
    pip_source_path: Path | None = None
    pip_corner: str = "bottom-right"
    pip_offset_ms: float = 0.0
    pip_has_audio: bool = False
    dub_audio_tracks: tuple[tuple[str, Path], ...] = ()
    dub_mix_mode: str = "replace_voice"  # replace_voice | voiceover_duck | multi_track
    source_language: str = "en"


@dataclass(frozen=True)
class RenderSpec:
    input_path: Path
    output_path: Path
    archetype: str = "code-screen"
    preset: str = "1080p60"  # 1080p60 (default) | 1440p60 (optional) | 9x16_60fps
    video_codec: str = "h264"  # h264 | hevc
    burn_ass_path: Path | None = None
    lut_path: Path | None = None
    color: ColorGradeConfig = ColorGradeConfig()
    audio: AudioMasteringConfig = AudioMasteringConfig()
    audio_profile: str = ""
    source_width: int = 1920
    source_height: int = 1080
    has_audio: bool = True
    audio_track_count: int = 1
    is_hdr: bool = False
    clips: tuple[ClipSegmentSpec, ...] = ()
    trim_start_ms: int | None = None
    trim_end_ms: int | None = None
    short_layout: str = "single-face"
    short_crop_x: float = 0.5
    overlay_pngs: tuple[tuple[Path, int, int], ...] = ()
    portrait_backdrop: str = "blur"  # blur | black
    bgm_path: Path | None = None
    has_narration: bool = False
    intro_outro_fade_sec: float = 0.0
    stabilize_video: str = "off"  # off | mild | strong
    vidstab_trf_path: Path | None = None
    pip_source_path: Path | None = None
    pip_corner: str = "bottom-right"
    pip_offset_ms: float = 0.0
    pip_has_audio: bool = False
    dub_audio_tracks: tuple[tuple[str, Path], ...] = ()
    dub_mix_mode: str = "replace_voice"  # replace_voice | voiceover_duck | multi_track
    source_language: str = "en"


def _resolve_audio_profile(spec: RenderSpec) -> str:
    if spec.audio_profile:
        return spec.audio_profile
    return get_recipe_spec(spec.archetype).audio_profile


def _pip_overlay_xy(corner: str) -> str:
    if corner == "top-left":
        return "36:36"
    if corner == "top-right":
        return "W-w-36:36"
    if corner == "bottom-left":
        return "36:H-h-36"
    return "W-w-36:H-h-36"


def _hdr_to_sdr_filter(is_hdr: bool, caps: FFmpegCapabilities) -> str:
    """Return BT.709 HDR-to-SDR tonemapping filter prefix when input is HLG/PQ HDR and zscale+tonemap are available."""
    if is_hdr and caps.has_hdr_tonemap:
        return (
            "zscale=t=linear:npl=100,format=gbrpf32le,tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
        )
    return ""


def _build_vcodec_args(caps: FFmpegCapabilities, video_codec: str = "h264") -> list[str]:
    if video_codec == "hevc":
        if caps.hevc_nvenc:
            return [
                "-c:v",
                "hevc_nvenc",
                "-preset",
                "p6",
                "-rc",
                "vbr",
                "-cq",
                "22",
                "-b:v",
                "20M",
                "-maxrate",
                "28M",
                "-tag:v",
                "hvc1",
            ]
        return ["-c:v", "libx265", "-preset", "fast", "-crf", "22", "-tag:v", "hvc1"]
    if caps.h264_nvenc:
        return [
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
    return ["-c:v", "libx264", "-preset", "fast", "-crf", "19"]


def _vidstab_transform_filter(spec: RenderSpec, caps: FFmpegCapabilities) -> str:
    if spec.stabilize_video == "off" or spec.vidstab_trf_path is None or not caps.has_vidstab:
        return ""
    smoothing, zoom = (24, 4) if spec.stabilize_video == "strong" else (10, 2)
    escaped = escape_ffmpeg_filter_path(spec.vidstab_trf_path)
    return f"vidstabtransform=input='{escaped}':smoothing={smoothing}:zoom={zoom}:optzoom=1"


def _is_approx_16_9(w: int, h: int) -> bool:
    if w <= 0 or h <= 0:
        return True
    return abs((w / h) - (16.0 / 9.0)) <= 0.04


def _landscape_scale_expr(src_w: int, src_h: int, target_w: int, target_h: int, scaler: str) -> str:
    if _is_approx_16_9(src_w, src_h):
        return f"scale={target_w}:{target_h}:flags={scaler}"
    return (
        f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease:flags={scaler},"
        f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2"
    )


def _build_scale_chain(
    *,
    target_w: int,
    target_h: int,
    scaler: str,
    spec: RenderSpec,
    in_pad: str,
    out_pad: str,
    pip_pad: str | None = None,
) -> list[str]:
    """Build landscape, portrait blurred-pillarbox, or 9:16 crash-proof scaling chains."""
    if spec.preset == "9x16_60fps":
        if spec.short_layout == "split-screen" and pip_pad is not None:
            return [
                f"{in_pad}scale={target_w}:{target_h // 2}:force_original_aspect_ratio=increase:flags={scaler},"
                f"crop={target_w}:{target_h // 2}[v_top]",
                f"{pip_pad}scale={target_w}:{target_h // 2}:force_original_aspect_ratio=increase:flags={scaler},"
                f"crop={target_w}:{target_h // 2}[v_bot]",
                f"[v_top][v_bot]vstack=inputs=2{out_pad}",
            ]
        if spec.short_layout == "split-screen" and spec.source_width > spec.source_height:
            return [
                f"{in_pad}split=2[s_top][s_bot]",
                f"[s_top]scale={target_w}:{target_h // 2}:force_original_aspect_ratio=increase:flags={scaler},"
                f"crop={target_w}:{target_h // 2}[v_top]",
                f"[s_bot]scale={target_w}:{target_h // 2}:force_original_aspect_ratio=increase:flags={scaler},"
                f"crop={target_w}:{target_h // 2}[v_bot]",
                f"[v_top][v_bot]vstack=inputs=2{out_pad}",
            ]
        cx = max(0.0, min(1.0, spec.short_crop_x))
        return [
            f"{in_pad}scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags={scaler},"
            f"crop={target_w}:{target_h}:x='max(0,min(iw-{target_w},(iw-{target_w})*{cx:.3f}))':y='(ih-{target_h})/2'{out_pad}"
        ]

    if spec.source_height > spec.source_width:
        if spec.portrait_backdrop == "black":
            return [
                f"{in_pad}scale={target_w}:{target_h}:force_original_aspect_ratio=decrease:flags={scaler},"
                f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2{out_pad}"
            ]
        return [
            f"{in_pad}split=2[p_bg][p_fg]",
            f"[p_bg]scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags=bilinear,"
            f"crop={target_w}:{target_h},boxblur=24:6[p_bg_blur]",
            f"[p_fg]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease:flags={scaler}[p_fg_fit]",
            f"[p_bg_blur][p_fg_fit]overlay=(W-w)/2:(H-h)/2{out_pad}",
        ]

    scale_expr = _landscape_scale_expr(
        spec.source_width or 1920,
        spec.source_height or 1080,
        target_w,
        target_h,
        scaler,
    )
    return [f"{in_pad}{scale_expr}{out_pad}"]


class FFmpegFiltergraphBuilder:
    """Builds strictly `shell=False` validated FFmpeg CLI argument lists."""

    @staticmethod
    def build_master_command(spec: RenderSpec, caps: FFmpegCapabilities) -> list[str]:
        recipe_spec = get_recipe_spec(spec.archetype)
        audio_profile = _resolve_audio_profile(spec)
        target_w, target_h = (
            (2560, 1440) if spec.preset == "1440p60" else (1080, 1920) if spec.preset == "9x16_60fps" else (1920, 1080)
        )
        scaler = recipe_spec.scaler
        cas_strength = recipe_spec.cas_strength
        color_expr = build_color_filter(spec.color, lut_path=spec.lut_path)
        af_expr = build_master_audio_filter(spec.audio, audio_profile)
        vcodec_args = _build_vcodec_args(caps, spec.video_codec)

        has_edl_clips = len(spec.clips) > 0 and spec.preset != "9x16_60fps"
        has_overlays = len(spec.overlay_pngs) > 0 and spec.preset != "9x16_60fps"
        has_bgm = spec.bgm_path is not None
        has_dub = len(spec.dub_audio_tracks) > 0
        has_pip = spec.pip_source_path is not None and not has_edl_clips
        is_portrait_to_16_9 = spec.preset != "9x16_60fps" and spec.source_height > spec.source_width
        is_split_short = (
            spec.preset == "9x16_60fps"
            and spec.short_layout == "split-screen"
            and (spec.source_width > spec.source_height or spec.pip_source_path is not None)
        )
        has_multitrack_audio = spec.has_audio and spec.audio_track_count >= 2
        needs_complex = (
            has_edl_clips
            or has_overlays
            or has_bgm
            or has_dub
            or has_pip
            or is_portrait_to_16_9
            or is_split_short
            or has_multitrack_audio
        )

        pre_input_args: list[str] = []
        trim_s_sec: float | None = None
        trim_dur_sec: float | None = None
        if spec.preset == "9x16_60fps" and spec.trim_start_ms is not None and spec.trim_end_ms is not None:
            trim_s_sec = max(0.0, spec.trim_start_ms / 1000.0)
            trim_dur_sec = max(0.5, (spec.trim_end_ms - spec.trim_start_ms) / 1000.0)
            pre_input_args = ["-ss", f"{trim_s_sec:.3f}", "-t", f"{trim_dur_sec:.3f}"]

        if not needs_complex:
            vf_parts: list[str] = []
            hdr_prefix = _hdr_to_sdr_filter(spec.is_hdr, caps)
            if hdr_prefix:
                vf_parts.append(hdr_prefix)
            if spec.preset == "9x16_60fps":
                cx = max(0.0, min(1.0, spec.short_crop_x))
                vf_parts.append(
                    f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags={scaler},"
                    f"crop={target_w}:{target_h}:x='max(0,min(iw-{target_w},(iw-{target_w})*{cx:.3f}))':y='(ih-{target_h})/2'"
                )
            else:
                vf_parts.append(
                    _landscape_scale_expr(
                        spec.source_width or 1920,
                        spec.source_height or 1080,
                        target_w,
                        target_h,
                        scaler,
                    )
                )
                vf_parts.append(f"cas=strength={cas_strength}")

            vf_parts.append("fps=60")
            vf_parts.append(color_expr)
            if spec.burn_ass_path is not None and caps.has_ass_filter:
                vf_parts.append(f"ass='{escape_ffmpeg_filter_path(spec.burn_ass_path)}'")

            vf_expr = validate_filter_text(",".join(vf_parts))
            args = [
                *pre_input_args,
                "-i",
                str(spec.input_path),
                "-map",
                "0:v:0",
                *(["-map", "0:a:0?"] if spec.has_audio else []),
                "-dn",
                "-sn",
                "-vf",
                vf_expr,
            ]
            if spec.has_audio:
                args.extend(["-af", af_expr])
            else:
                args.append("-an")
            args.extend(
                [
                    *vcodec_args,
                    "-fps_mode",
                    "cfr",
                    "-metadata:s:v:0",
                    "rotate=0",
                    "-pix_fmt",
                    "yuv420p",
                    "-colorspace",
                    "bt709",
                    "-color_primaries",
                    "bt709",
                    "-color_trc",
                    "bt709",
                ]
            )
            if spec.has_audio:
                args.extend(["-c:a", "aac", "-b:a", "256k"])
            args.extend(["-movflags", "+faststart", str(spec.output_path)])
            return sanitize_ffmpeg_command(args)

        # Complex filtergraph path: EDL concat + dual-cam PiP + portrait pillarbox + overlays + BGM/mastered audio
        fc_chains: list[str] = []
        video_inputs: list[Path] = [spec.input_path]
        video_index_map: dict[Path, int] = {spec.input_path: 0}
        if has_edl_clips:
            for clip in spec.clips:
                if clip.source_path is not None and clip.source_path not in video_index_map:
                    video_index_map[clip.source_path] = len(video_inputs)
                    video_inputs.append(clip.source_path)

        extra_inputs: list[str] = []
        for extra_vid in video_inputs[1:]:
            extra_inputs.extend(["-i", str(extra_vid)])

        pip_idx: int | None = None
        if has_pip and spec.pip_source_path is not None:
            pip_idx = len(video_inputs)
            if trim_s_sec is not None and trim_dur_sec is not None:
                pip_s = max(0.0, trim_s_sec + spec.pip_offset_ms / 1000.0)
                extra_inputs.extend(["-ss", f"{pip_s:.3f}", "-t", f"{trim_dur_sec:.3f}"])
            elif abs(spec.pip_offset_ms) >= 5.0:
                pip_s = max(0.0, spec.pip_offset_ms / 1000.0)
                extra_inputs.extend(["-ss", f"{pip_s:.3f}"])
            extra_inputs.extend(["-i", str(spec.pip_source_path)])

        next_idx = len(video_inputs) + (1 if pip_idx is not None else 0)
        bgm_idx: int | None = None
        if has_bgm and spec.bgm_path is not None:
            bgm_idx = next_idx
            next_idx += 1
            extra_inputs.extend(["-stream_loop", "-1", "-i", str(spec.bgm_path)])

        overlay_start_idx = next_idx
        for png_path, _ov_s, _ov_e in spec.overlay_pngs if has_overlays else ():
            extra_inputs.extend(["-i", str(png_path)])
            next_idx += 1

        dub_input_indices: list[tuple[str, int]] = []
        for dub_lang, dub_wav in spec.dub_audio_tracks:
            dub_input_indices.append((dub_lang, next_idx))
            extra_inputs.extend(["-i", str(dub_wav)])
            next_idx += 1

        clips_have_audio = (
            any(c.has_audio for c in spec.clips)
            if has_edl_clips
            else (spec.has_audio or (pip_idx is not None and spec.pip_has_audio))
        )
        already_scaled = False
        if has_edl_clips:
            multi_source = len(video_inputs) > 1
            concat_inputs: list[str] = []
            for idx, clip in enumerate(spec.clips):
                in_idx = video_index_map.get(clip.source_path, 0) if clip.source_path is not None else 0
                c_w = clip.source_width or spec.source_width or 1920
                c_h = clip.source_height or spec.source_height or 1080
                s_sec = max(0.0, clip.source_in_ms / 1000.0)
                e_sec = max(s_sec + 0.1, clip.source_out_ms / 1000.0)
                v_tag = f"[cv{idx}]"
                z = max(1.0, min(2.5, clip.zoom_scale))
                crop_expr = ""
                if z > 1.01:
                    cx = max(0.0, min(1.0, clip.zoom_center_x))
                    cy = max(0.0, min(1.0, clip.zoom_center_y))
                    crop_expr = f",crop=trunc(iw/{z:.2f}/2)*2:trunc(ih/{z:.2f}/2)*2:(iw-ow)*{cx:.2f}:(ih-oh)*{cy:.2f}"

                hdr_prefix = _hdr_to_sdr_filter(clip.is_hdr, caps)
                hdr_chain = f",{hdr_prefix}" if hdr_prefix else ""

                if multi_source or not is_portrait_to_16_9:
                    if c_h > c_w:
                        norm_expr = (
                            f",scale={target_w}:{target_h}:force_original_aspect_ratio=decrease:flags={scaler},"
                            f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2"
                        )
                    else:
                        norm_expr = f",{_landscape_scale_expr(c_w, c_h, target_w, target_h, scaler)}"
                    already_scaled = True
                else:
                    norm_expr = f",scale={spec.source_width}:{spec.source_height}:flags={scaler}" if z > 1.01 else ""

                fc_chains.append(
                    f"[{in_idx}:v]trim=start={s_sec:.3f}:end={e_sec:.3f},setpts=PTS-STARTPTS"
                    f"{hdr_chain}{crop_expr}{norm_expr},fps=60,setsar=1,format=yuv420p{v_tag}"
                )
                concat_inputs.append(v_tag)
                if clips_have_audio:
                    a_tag = f"[ca{idx}]"
                    if clip.has_audio and clip.audio_track_count >= 2:
                        ratio = max(2.0, min(12.0, abs(spec.audio.game_ducking_db) * 0.6))
                        fc_chains.append(
                            f"[{in_idx}:a:0]atrim=start={s_sec:.3f}:end={e_sec:.3f},asetpts=PTS-STARTPTS,"
                            f"aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[cmic_sc_{idx}][cmic_mix_{idx}]"
                        )
                        fc_chains.append(
                            f"[{in_idx}:a:1]atrim=start={s_sec:.3f}:end={e_sec:.3f},asetpts=PTS-STARTPTS,"
                            f"aformat=sample_rates=48000:channel_layouts=stereo[cgame_{idx}]"
                        )
                        fc_chains.append(
                            f"[cgame_{idx}][cmic_sc_{idx}]sidechaincompress=threshold=0.03:ratio={ratio:.1f}:attack=25:release=250[cduck_{idx}]"
                        )
                        fc_chains.append(
                            f"[cduck_{idx}][cmic_mix_{idx}]amix=inputs=2:duration=first:normalize=0{a_tag}"
                        )
                    elif clip.has_audio:
                        fc_chains.append(
                            f"[{in_idx}:a]atrim=start={s_sec:.3f}:end={e_sec:.3f},asetpts=PTS-STARTPTS,"
                            f"aformat=sample_rates=48000:channel_layouts=stereo{a_tag}"
                        )
                    else:
                        dur_sec = max(0.1, e_sec - s_sec)
                        fc_chains.append(
                            f"anullsrc=r=48000:cl=stereo,atrim=duration={dur_sec:.3f},asetpts=PTS-STARTPTS{a_tag}"
                        )
                    concat_inputs.append(a_tag)
            a_streams = 1 if clips_have_audio else 0
            out_pads = "[v_base][a_base]" if clips_have_audio else "[v_base]"
            fc_chains.append(f"{''.join(concat_inputs)}concat=n={len(spec.clips)}:v=1:a={a_streams}{out_pads}")
            v_cur = "[v_base]"
            a_cur = "[a_base]"
        else:
            hdr_main = _hdr_to_sdr_filter(spec.is_hdr, caps)
            if hdr_main:
                fc_chains.append(f"[0:v]{hdr_main}[v_sdr]")
                v_cur = "[v_sdr]"
            else:
                v_cur = "[0:v]"
            a_cur = "[0:a]"
            if pip_idx is not None and spec.has_audio and spec.pip_has_audio:
                ratio = max(2.0, min(12.0, abs(spec.audio.game_ducking_db) * 0.6))
                fc_chains.append(
                    f"[{pip_idx}:a:0]aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[pmic_sc][pmic_mix]"
                )
                fc_chains.append("[0:a:0]aformat=sample_rates=48000:channel_layouts=stereo[psrc]")
                fc_chains.append(
                    f"[psrc][pmic_sc]sidechaincompress=threshold=0.03:ratio={ratio:.1f}:attack=25:release=250[pduck]"
                )
                fc_chains.append("[pduck][pmic_mix]amix=inputs=2:duration=first:normalize=0[a_pip_mix]")
                a_cur = "[a_pip_mix]"
            elif pip_idx is not None and not spec.has_audio and spec.pip_has_audio:
                a_cur = f"[{pip_idx}:a:0]"
            elif has_multitrack_audio:
                ratio = max(2.0, min(12.0, abs(spec.audio.game_ducking_db) * 0.6))
                fc_chains.append("[0:a:0]aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[mic_sc][mic_mix]")
                fc_chains.append("[0:a:1]aformat=sample_rates=48000:channel_layouts=stereo[game_norm]")
                fc_chains.append(
                    f"[game_norm][mic_sc]sidechaincompress=threshold=0.03:ratio={ratio:.1f}:attack=25:release=250[ducked]"
                )
                fc_chains.append("[ducked][mic_mix]amix=inputs=2:duration=first:normalize=0[a_ducked]")
                a_cur = "[a_ducked]"

        if not already_scaled:
            fc_chains.extend(
                _build_scale_chain(
                    target_w=target_w,
                    target_h=target_h,
                    scaler=scaler,
                    spec=spec,
                    in_pad=v_cur,
                    out_pad="[v_scaled]",
                    pip_pad=f"[{pip_idx}:v:0]" if (pip_idx is not None and is_split_short) else None,
                )
            )
            v_cur = "[v_scaled]"

        # Composite 16:9 dual-cam PiP overlay when NOT already stacked in 9:16 split-screen
        if pip_idx is not None and not is_split_short:
            pip_w = max(240, (int(round(target_w * 0.26)) // 2) * 2)
            xy = _pip_overlay_xy(spec.pip_corner)
            fc_chains.append(
                f"[{pip_idx}:v:0]scale={pip_w}:-2:flags={scaler},pad=iw+6:ih+6:3:3:color=#F59E0B[v_pip_box]"
            )
            fc_chains.append(f"{v_cur}[v_pip_box]overlay={xy}:eof_action=pass:shortest=0[v_pipped]")
            v_cur = "[v_pipped]"

        post_parts: list[str] = []
        if spec.preset != "9x16_60fps":
            post_parts.append(f"cas=strength={cas_strength}")
        post_parts.append("fps=60")
        post_parts.append(color_expr)
        if spec.burn_ass_path is not None and caps.has_ass_filter:
            post_parts.append(f"ass='{escape_ffmpeg_filter_path(spec.burn_ass_path)}'")
        fc_chains.append(f"{v_cur}{','.join(post_parts)}[v_graded]")
        v_cur = "[v_graded]"

        if has_overlays:
            for idx, (_png_path, ov_s, ov_e) in enumerate(spec.overlay_pngs, start=overlay_start_idx):
                s_sec = max(0.0, ov_s / 1000.0)
                e_sec = max(s_sec + 0.5, ov_e / 1000.0)
                next_pad = f"[v_ov_{idx}]"
                fc_chains.append(
                    f"{v_cur}[{idx}:v]overlay=0:0:eof_action=repeat:enable='between(t,{s_sec:.2f},{e_sec:.2f})'{next_pad}"
                )
                v_cur = next_pad

        output_has_audio = False
        needs_shortest = False
        extra_audio_maps: list[tuple[str, str, str, bool]] = []
        if dub_input_indices and spec.dub_mix_mode == "replace_voice":
            dub_lang, dub_i = dub_input_indices[0]
            fc_chains.extend(
                build_dub_replace_chains(
                    spec.audio,
                    dub_pad=f"[{dub_i}:a]",
                    bgm_pad=f"[{bgm_idx}:a]" if bgm_idx is not None else None,
                    out_pad="[a_master]",
                    audio_profile=audio_profile,
                )
            )
            a_cur = "[a_master]"
            output_has_audio = True
            d_spec = get_language_spec(dub_lang)
            extra_audio_maps.append((a_cur, d_spec.iso639_2, f"{d_spec.label_native} (Dub)", True))
        elif dub_input_indices and spec.dub_mix_mode == "voiceover_duck" and clips_have_audio:
            dub_lang, dub_i = dub_input_indices[0]
            fc_chains.extend(
                build_dub_voiceover_duck_chains(
                    spec.audio,
                    orig_pad=a_cur,
                    dub_pad=f"[{dub_i}:a]",
                    out_pad="[a_master]",
                    audio_profile=audio_profile,
                )
            )
            a_cur = "[a_master]"
            output_has_audio = True
            d_spec = get_language_spec(dub_lang)
            extra_audio_maps.append((a_cur, d_spec.iso639_2, f"{d_spec.label_native} (VO)", True))
        elif dub_input_indices and spec.dub_mix_mode == "multi_track":
            if clips_have_audio:
                fc_chains.append(f"{a_cur}{af_expr}[a_master]")
                src_spec = get_language_spec(spec.source_language)
                extra_audio_maps.append(("[a_master]", src_spec.iso639_2, f"Original ({src_spec.label_native})", True))
                output_has_audio = True
            for d_pos, (dub_lang, dub_i) in enumerate(dub_input_indices):
                d_pad = f"[a_dub_{d_pos}]"
                fc_chains.append(f"[{dub_i}:a]aformat=sample_rates=48000:channel_layouts=stereo,{af_expr}{d_pad}")
                d_spec = get_language_spec(dub_lang)
                extra_audio_maps.append(
                    (d_pad, d_spec.iso639_2, f"{d_spec.label_native} (Dub)", not output_has_audio and d_pos == 0)
                )
                output_has_audio = True
        elif bgm_idx is not None and clips_have_audio:
            fc_chains.extend(
                build_bgm_mix_chains(
                    spec.audio,
                    main_pad=a_cur,
                    bgm_pad=f"[{bgm_idx}:a]",
                    out_pad="[a_master]",
                    audio_profile=audio_profile,
                    has_narration=spec.has_narration,
                )
            )
            a_cur = "[a_master]"
            output_has_audio = True
        elif bgm_idx is not None:
            bgm_vol = max(-24.0, min(0.0, spec.audio.bgm_volume_db))
            fc_chains.append(
                f"[{bgm_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={bgm_vol:.1f}dB,{af_expr}[a_master]"
            )
            a_cur = "[a_master]"
            output_has_audio = True
            needs_shortest = True
        elif clips_have_audio:
            fc_chains.append(f"{a_cur}{af_expr}[a_master]")
            a_cur = "[a_master]"
            output_has_audio = True

        fc_expr = validate_complex_filtergraph(";".join(fc_chains))
        args = [
            *pre_input_args,
            "-i",
            str(spec.input_path),
            *extra_inputs,
            "-dn",
            "-sn",
            "-filter_complex",
            fc_expr,
            "-map",
            v_cur,
        ]
        if extra_audio_maps:
            for pad, _iso, _title, _is_def in extra_audio_maps:
                args.extend(["-map", pad])
        elif output_has_audio:
            args.extend(["-map", a_cur])
        else:
            args.append("-an")
        args.extend(
            [
                *vcodec_args,
                "-fps_mode",
                "cfr",
                "-metadata:s:v:0",
                "rotate=0",
                "-pix_fmt",
                "yuv420p",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
            ]
        )
        if output_has_audio:
            args.extend(["-c:a", "aac", "-b:a", "256k"])
            for s_idx, (_pad, iso_code, title, is_def) in enumerate(extra_audio_maps):
                args.extend(
                    [
                        f"-metadata:s:a:{s_idx}",
                        f"language={iso_code}",
                        f"-metadata:s:a:{s_idx}",
                        f"title={title}",
                        f"-disposition:a:{s_idx}",
                        "default" if is_def else "0",
                    ]
                )
        if needs_shortest:
            args.append("-shortest")
        args.extend(["-movflags", "+faststart", str(spec.output_path)])
        return sanitize_ffmpeg_command(args)

    @staticmethod
    def build_vidstab_detect_command(input_path: Path, trf_path: Path, *, shakiness: int = 5) -> list[str]:
        """Build pass-1 FFmpeg libvidstab motion detection command writing transform vectors to `trf_path`."""
        escaped = escape_ffmpeg_filter_path(trf_path)
        vf = validate_filter_text(f"vidstabdetect=shakiness={shakiness}:accuracy=12:result='{escaped}'")
        return sanitize_ffmpeg_command(
            ["-i", str(input_path), "-map", "0:v:0", "-dn", "-sn", "-vf", vf, "-f", "null", "-"]
        )

    @staticmethod
    def build_clip_segment_command(
        clip: ClipSegmentSpec,
        spec: RenderSpec,
        seg_output_path: Path,
        caps: FFmpegCapabilities,
        *,
        force_audio_track: bool = True,
    ) -> list[str]:
        """Build a fast pre-input-seeked (`-ss`/`-to`) segment render with speed (up to 4x), dual-cam PiP & fades."""
        recipe_spec = get_recipe_spec(spec.archetype)
        target_w, target_h = (2560, 1440) if spec.preset == "1440p60" else (1920, 1080)
        scaler = recipe_spec.scaler
        cas_strength = recipe_spec.cas_strength
        color_expr = build_color_filter(spec.color, lut_path=spec.lut_path)
        vcodec_args = _build_vcodec_args(caps, spec.video_codec)

        src_path = clip.source_path or spec.input_path
        c_w = clip.source_width or spec.source_width or 1920
        c_h = clip.source_height or spec.source_height or 1080
        s_sec = max(0.0, clip.source_in_ms / 1000.0)
        e_sec = max(s_sec + 0.1, clip.source_out_ms / 1000.0)
        dur_sec = max(0.1, e_sec - s_sec)
        spd = max(0.5, min(4.0, float(getattr(clip, "speed", 1.0))))
        eff_dur = max(0.1, dur_sec / spd)

        v_parts: list[str] = []
        hdr_prefix = _hdr_to_sdr_filter(clip.is_hdr or spec.is_hdr, caps)
        if hdr_prefix:
            v_parts.append(hdr_prefix)
        if abs(spd - 1.0) >= 0.01:
            v_parts.append(f"setpts=PTS/{spd:.3f}")
        z = max(1.0, min(2.5, clip.zoom_scale))
        if z > 1.01:
            cx = max(0.0, min(1.0, clip.zoom_center_x))
            cy = max(0.0, min(1.0, clip.zoom_center_y))
            v_parts.append(f"crop=trunc(iw/{z:.2f}/2)*2:trunc(ih/{z:.2f}/2)*2:(iw-ow)*{cx:.2f}:(ih-oh)*{cy:.2f}")

        has_pip = clip.pip_source_path is not None and clip.pip_source_path != src_path
        v_stage_pad = "[v_base]" if has_pip else "[v_out]"

        if c_h > c_w:
            fc_v = [
                f"[0:v:0]{','.join(v_parts) + ',' if v_parts else ''}split=2[p_bg][p_fg]",
                f"[p_bg]scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags=bilinear,"
                f"crop={target_w}:{target_h},boxblur=24:6[p_bg_blur]",
                f"[p_fg]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease:flags={scaler}[p_fg_fit]",
                f"[p_bg_blur][p_fg_fit]overlay=(W-w)/2:(H-h)/2,cas=strength={cas_strength},"
                f"settb=AVTB,fps=60,setsar=1,{color_expr},format=yuv420p{v_stage_pad}",
            ]
        else:
            v_parts.append(_landscape_scale_expr(c_w, c_h, target_w, target_h, scaler))
            v_parts.extend(
                [f"cas=strength={cas_strength}", "settb=AVTB", "fps=60", "setsar=1", color_expr, "format=yuv420p"]
            )
            fc_v = [f"[0:v:0]{','.join(v_parts)}{v_stage_pad}"]

        extra_inputs: list[str] = []
        if has_pip and clip.pip_source_path is not None:
            pip_s = max(0.0, s_sec + clip.pip_offset_ms / 1000.0)
            pip_e = max(pip_s + 0.1, e_sec + clip.pip_offset_ms / 1000.0)
            extra_inputs.extend(["-ss", f"{pip_s:.3f}", "-to", f"{pip_e:.3f}", "-i", str(clip.pip_source_path)])
            pip_w = max(240, (int(round(target_w * 0.26)) // 2) * 2)
            pip_spd = f",setpts=PTS/{spd:.3f}" if abs(spd - 1.0) >= 0.01 else ""
            xy = _pip_overlay_xy(clip.pip_corner)
            fc_v.append(
                f"[1:v:0]scale={pip_w}:-2:flags={scaler}{pip_spd},fps=60,pad=iw+6:ih+6:3:3:color=#F59E0B[v_pip_seg]"
            )
            fc_v.append(f"[v_base][v_pip_seg]overlay={xy}:eof_action=pass:shortest=0[v_out]")

        a_chains: list[str] = []
        emit_audio = force_audio_track or clip.has_audio or (has_pip and clip.pip_has_audio)
        atempo_str = build_atempo_filter(spd)
        ramp_s = min(0.025, max(0.015, clip.crossfade_ms / 1000.0)) if clip.crossfade_ms >= 15 else 0.0
        fade_tail = ""
        if ramp_s > 0.0 and eff_dur > 0.1:
            fade_out_st = max(0.0, eff_dur - ramp_s)
            fade_tail = f",afade=t=in:st=0:d={ramp_s:.3f},afade=t=out:st={fade_out_st:.3f}:d={ramp_s:.3f}"
        tempo_tail = f",{atempo_str}" if atempo_str else ""

        if emit_audio:
            if has_pip and clip.has_audio and clip.pip_has_audio:
                ratio = max(2.0, min(12.0, abs(spec.audio.game_ducking_db) * 0.6))
                a_chains.extend(
                    [
                        "[1:a:0]aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[pmic_sc][pmic_mix]",
                        "[0:a:0]aformat=sample_rates=48000:channel_layouts=stereo[psrc]",
                        f"[psrc][pmic_sc]sidechaincompress=threshold=0.03:ratio={ratio:.1f}:attack=25:release=250[pduck]",
                        f"[pduck][pmic_mix]amix=inputs=2:duration=first:normalize=0{tempo_tail}{fade_tail}[a_out]",
                    ]
                )
            elif has_pip and not clip.has_audio and clip.pip_has_audio:
                a_chains.append(
                    f"[1:a:0]aformat=sample_rates=48000:channel_layouts=stereo{tempo_tail}{fade_tail}[a_out]"
                )
            elif clip.has_audio and clip.audio_track_count >= 2:
                ratio = max(2.0, min(12.0, abs(spec.audio.game_ducking_db) * 0.6))
                a_chains.extend(
                    [
                        "[0:a:0]aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[cmic_sc][cmic_mix]",
                        "[0:a:1]aformat=sample_rates=48000:channel_layouts=stereo[cgame]",
                        f"[cgame][cmic_sc]sidechaincompress=threshold=0.03:ratio={ratio:.1f}:attack=25:release=250[cduck]",
                        f"[cduck][cmic_mix]amix=inputs=2:duration=first:normalize=0{tempo_tail}{fade_tail}[a_out]",
                    ]
                )
            elif clip.has_audio:
                a_chains.append(
                    f"[0:a:0]aformat=sample_rates=48000:channel_layouts=stereo{tempo_tail}{fade_tail}[a_out]"
                )
            else:
                a_chains.append(f"anullsrc=r=48000:cl=stereo,atrim=duration={eff_dur:.3f},asetpts=PTS-STARTPTS[a_out]")

        fc_expr = validate_complex_filtergraph(";".join([*fc_v, *a_chains]))
        args = [
            "-ss",
            f"{s_sec:.3f}",
            "-to",
            f"{e_sec:.3f}",
            "-i",
            str(src_path),
            *extra_inputs,
            "-dn",
            "-sn",
            "-filter_complex",
            fc_expr,
            "-map",
            "[v_out]",
        ]
        if emit_audio:
            args.extend(["-map", "[a_out]"])
        else:
            args.append("-an")
        args.extend(
            [
                *vcodec_args,
                "-fps_mode",
                "cfr",
                "-metadata:s:v:0",
                "rotate=0",
                "-pix_fmt",
                "yuv420p",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
            ]
        )
        if emit_audio:
            args.extend(["-c:a", "aac", "-b:a", "192k"])
        args.extend(["-movflags", "+faststart", str(seg_output_path)])
        return sanitize_ffmpeg_command(args)

    @staticmethod
    def build_concat_finalize_command(
        concat_list_path: Path,
        spec: RenderSpec,
        caps: FFmpegCapabilities,
        *,
        has_segment_audio: bool,
        segment_inputs: list[tuple[Path, float, str, int]] | None = None,
    ) -> list[str]:
        """Concatenate pre-rendered segments with optional xfade/acrossfade, vidstab, fades, BGM, overlays, ASS."""
        audio_profile = _resolve_audio_profile(spec)
        af_expr = build_master_audio_filter(spec.audio, audio_profile)
        vcodec_args = _build_vcodec_args(caps, spec.video_codec)
        has_overlays = len(spec.overlay_pngs) > 0
        has_bgm = spec.bgm_path is not None
        has_dub = len(spec.dub_audio_tracks) > 0
        burn_ass = spec.burn_ass_path is not None and caps.has_ass_filter
        vidstab_flt = _vidstab_transform_filter(spec, caps)
        fade_sec = max(0.0, min(2.0, float(spec.intro_outro_fade_sec)))
        use_xfade = bool(
            segment_inputs
            and len(segment_inputs) >= 2
            and any(tr in ("crossfade", "fadeblack") for _, _, tr, _ in segment_inputs[1:])
        )

        # Fast path: pure stream copy concat when no filters/audio mastering/transitions needed
        if (
            not use_xfade
            and not has_overlays
            and not has_bgm
            and not has_dub
            and not burn_ass
            and not has_segment_audio
            and not vidstab_flt
            and fade_sec <= 0.01
        ):
            return sanitize_ffmpeg_command(
                [
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_list_path),
                    "-dn",
                    "-sn",
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(spec.output_path),
                ]
            )

        base_inputs: list[str] = []
        extra_inputs: list[str] = []
        fc_chains: list[str] = []
        total_dur_sec = 0.0

        if use_xfade and segment_inputs is not None:
            for seg_path, _seg_dur, _tr, _xf_ms in segment_inputs:
                base_inputs.extend(["-i", str(seg_path)])
            v_cur = "[0:v:0]"
            a_cur = "[0:a:0]"
            total_dur_sec = max(0.2, segment_inputs[0][1])
            for idx in range(1, len(segment_inputs)):
                _sp, seg_dur, tr_type, xf_ms = segment_inputs[idx]
                prev_dur = max(0.2, segment_inputs[idx - 1][1])
                cur_dur = max(0.2, seg_dur)
                if tr_type in ("crossfade", "fadeblack"):
                    td = min(0.5, max(0.15, xf_ms / 1000.0))
                    td = min(td, 0.35 * min(prev_dur, cur_dur))
                    xf_mode = "fadeblack" if tr_type == "fadeblack" else "fade"
                    offset = max(0.05, total_dur_sec - td)
                    v_next = f"[vx_{idx}]"
                    fc_chains.append(
                        f"{v_cur}[{idx}:v:0]xfade=transition={xf_mode}:duration={td:.3f}:offset={offset:.3f}{v_next}"
                    )
                    v_cur = v_next
                    if has_segment_audio:
                        a_next = f"[ax_{idx}]"
                        fc_chains.append(f"{a_cur}[{idx}:a:0]acrossfade=d={td:.3f}:c1=tri:c2=tri{a_next}")
                        a_cur = a_next
                    total_dur_sec = max(0.2, total_dur_sec + cur_dur - td)
                else:
                    v_next = f"[vc_{idx}]"
                    a_next = f"[ac_{idx}]"
                    if has_segment_audio:
                        fc_chains.append(f"{v_cur}{a_cur}[{idx}:v:0][{idx}:a:0]concat=n=2:v=1:a=1{v_next}{a_next}")
                        a_cur = a_next
                    else:
                        fc_chains.append(f"{v_cur}[{idx}:v:0]concat=n=2:v=1:a=0{v_next}")
                    v_cur = v_next
                    total_dur_sec += cur_dur
            next_input_idx = len(segment_inputs)
        else:
            base_inputs = ["-f", "concat", "-safe", "0", "-i", str(concat_list_path)]
            v_cur = "[0:v:0]"
            a_cur = "[0:a:0]"
            next_input_idx = 1
            if segment_inputs:
                total_dur_sec = sum(max(0.1, d) for _, d, _, _ in segment_inputs)

        bgm_idx: int | None = None
        if has_bgm and spec.bgm_path is not None:
            bgm_idx = next_input_idx
            next_input_idx += 1
            extra_inputs.extend(["-stream_loop", "-1", "-i", str(spec.bgm_path)])
        overlay_start_idx = next_input_idx
        for png_path, _ov_s, _ov_e in spec.overlay_pngs:
            extra_inputs.extend(["-i", str(png_path)])
            next_input_idx += 1

        dub_input_indices: list[tuple[str, int]] = []
        for dub_lang, dub_wav in spec.dub_audio_tracks:
            dub_input_indices.append((dub_lang, next_input_idx))
            extra_inputs.extend(["-i", str(dub_wav)])
            next_input_idx += 1

        post_v: list[str] = []
        if vidstab_flt:
            post_v.append(vidstab_flt)
        if burn_ass and spec.burn_ass_path is not None:
            post_v.append(f"ass='{escape_ffmpeg_filter_path(spec.burn_ass_path)}'")
        if fade_sec > 0.01:
            post_v.append(f"fade=t=in:st=0:d={fade_sec:.2f}")
            if total_dur_sec > fade_sec * 2.0 + 0.2:
                post_v.append(f"fade=t=out:st={total_dur_sec - fade_sec:.2f}:d={fade_sec:.2f}")
        if post_v:
            fc_chains.append(f"{v_cur}{','.join(post_v)}[v_post]")
            v_cur = "[v_post]"

        if has_overlays:
            for idx, (_png_path, ov_s, ov_e) in enumerate(spec.overlay_pngs, start=overlay_start_idx):
                s_sec = max(0.0, ov_s / 1000.0)
                e_sec = max(s_sec + 0.5, ov_e / 1000.0)
                next_pad = f"[v_ov_{idx}]"
                fc_chains.append(
                    f"{v_cur}[{idx}:v]overlay=0:0:eof_action=repeat:enable='between(t,{s_sec:.2f},{e_sec:.2f})'{next_pad}"
                )
                v_cur = next_pad

        a_fade_suffix = ""
        if fade_sec > 0.01:
            a_fade_suffix = f",afade=t=in:st=0:d={fade_sec:.2f}"
            if total_dur_sec > fade_sec * 2.0 + 0.2:
                a_fade_suffix += f",afade=t=out:st={total_dur_sec - fade_sec:.2f}:d={fade_sec:.2f}"

        output_has_audio = False
        needs_shortest = False
        extra_audio_maps: list[tuple[str, str, str, bool]] = []
        if dub_input_indices and spec.dub_mix_mode == "replace_voice":
            dub_lang, dub_i = dub_input_indices[0]
            fc_chains.extend(
                build_dub_replace_chains(
                    spec.audio,
                    dub_pad=f"[{dub_i}:a]",
                    bgm_pad=f"[{bgm_idx}:a]" if bgm_idx is not None else None,
                    out_pad="[a_pre_fade]" if a_fade_suffix else "[a_master]",
                    audio_profile=audio_profile,
                )
            )
            if a_fade_suffix:
                fc_chains.append(f"[a_pre_fade]anull{a_fade_suffix}[a_master]")
            a_cur = "[a_master]"
            output_has_audio = True
            d_spec = get_language_spec(dub_lang)
            extra_audio_maps.append((a_cur, d_spec.iso639_2, f"{d_spec.label_native} (Dub)", True))
        elif dub_input_indices and spec.dub_mix_mode == "voiceover_duck" and has_segment_audio:
            dub_lang, dub_i = dub_input_indices[0]
            fc_chains.extend(
                build_dub_voiceover_duck_chains(
                    spec.audio,
                    orig_pad=a_cur,
                    dub_pad=f"[{dub_i}:a]",
                    out_pad="[a_pre_fade]" if a_fade_suffix else "[a_master]",
                    audio_profile=audio_profile,
                )
            )
            if a_fade_suffix:
                fc_chains.append(f"[a_pre_fade]anull{a_fade_suffix}[a_master]")
            a_cur = "[a_master]"
            output_has_audio = True
            d_spec = get_language_spec(dub_lang)
            extra_audio_maps.append((a_cur, d_spec.iso639_2, f"{d_spec.label_native} (VO)", True))
        elif dub_input_indices and spec.dub_mix_mode == "multi_track":
            if has_segment_audio:
                fc_chains.append(f"{a_cur}{af_expr}{a_fade_suffix}[a_master]")
                src_spec = get_language_spec(spec.source_language)
                extra_audio_maps.append(("[a_master]", src_spec.iso639_2, f"Original ({src_spec.label_native})", True))
                output_has_audio = True
            for d_pos, (dub_lang, dub_i) in enumerate(dub_input_indices):
                d_pad = f"[a_dub_{d_pos}]"
                fc_chains.append(
                    f"[{dub_i}:a]aformat=sample_rates=48000:channel_layouts=stereo,{af_expr}{a_fade_suffix}{d_pad}"
                )
                d_spec = get_language_spec(dub_lang)
                extra_audio_maps.append(
                    (d_pad, d_spec.iso639_2, f"{d_spec.label_native} (Dub)", not output_has_audio and d_pos == 0)
                )
                output_has_audio = True
        elif bgm_idx is not None and has_segment_audio:
            fc_chains.extend(
                build_bgm_mix_chains(
                    spec.audio,
                    main_pad=a_cur,
                    bgm_pad=f"[{bgm_idx}:a]",
                    out_pad="[a_pre_fade]" if a_fade_suffix else "[a_master]",
                    audio_profile=audio_profile,
                    has_narration=spec.has_narration,
                )
            )
            if a_fade_suffix:
                fc_chains.append(f"[a_pre_fade]anull{a_fade_suffix}[a_master]")
            a_cur = "[a_master]"
            output_has_audio = True
        elif bgm_idx is not None:
            bgm_vol = max(-24.0, min(0.0, spec.audio.bgm_volume_db))
            fc_chains.append(
                f"[{bgm_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={bgm_vol:.1f}dB,"
                f"{af_expr}{a_fade_suffix}[a_master]"
            )
            a_cur = "[a_master]"
            output_has_audio = True
            needs_shortest = True
        elif has_segment_audio:
            fc_chains.append(f"{a_cur}{af_expr}{a_fade_suffix}[a_master]")
            a_cur = "[a_master]"
            output_has_audio = True

        needs_v_encode = bool(use_xfade or burn_ass or has_overlays or vidstab_flt or fade_sec > 0.01)
        args = [*base_inputs, *extra_inputs, "-dn", "-sn"]
        if fc_chains:
            args.extend(["-filter_complex", validate_complex_filtergraph(";".join(fc_chains))])
        args.extend(["-map", v_cur if needs_v_encode else "0:v:0"])
        if extra_audio_maps:
            for pad, _iso, _title, _is_def in extra_audio_maps:
                args.extend(["-map", pad])
        elif output_has_audio:
            args.extend(["-map", a_cur])
        else:
            args.append("-an")
        if needs_v_encode:
            args.extend(
                [
                    *vcodec_args,
                    "-fps_mode",
                    "cfr",
                    "-metadata:s:v:0",
                    "rotate=0",
                    "-pix_fmt",
                    "yuv420p",
                    "-colorspace",
                    "bt709",
                    "-color_primaries",
                    "bt709",
                    "-color_trc",
                    "bt709",
                ]
            )
        else:
            args.extend(["-c:v", "copy"])
        if output_has_audio:
            args.extend(["-c:a", "aac", "-b:a", "256k"])
            for s_idx, (_pad, iso_code, title, is_def) in enumerate(extra_audio_maps):
                args.extend(
                    [
                        f"-metadata:s:a:{s_idx}",
                        f"language={iso_code}",
                        f"-metadata:s:a:{s_idx}",
                        f"title={title}",
                        f"-disposition:a:{s_idx}",
                        "default" if is_def else "0",
                    ]
                )
        if needs_shortest:
            args.append("-shortest")
        args.extend(["-movflags", "+faststart", str(spec.output_path)])
        return sanitize_ffmpeg_command(args)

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
        return sanitize_ffmpeg_command(args)
