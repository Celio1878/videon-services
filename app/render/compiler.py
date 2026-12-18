"""Sanitized FFmpeg filtergraph compiler for 1440p 60fps mastering, 9:16 Shorts, and Linux DNxHR."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.audio.mastering import (
    AudioMasteringConfig,
    build_gym_bgm_mix_chains,
    build_gym_sfx_bed_filter,
    build_voice_master_filter,
)
from app.color.grading import ColorGradeConfig, build_color_filter
from app.core.security import (
    escape_ffmpeg_filter_path,
    sanitize_ffmpeg_command,
    validate_complex_filtergraph,
    validate_filter_text,
)
from app.ingest.runner import FFmpegCapabilities


@dataclass(frozen=True)
class ClipSegmentSpec:
    source_in_ms: int
    source_out_ms: int
    zoom_scale: float = 1.0
    zoom_center_x: float = 0.5
    zoom_center_y: float = 0.5
    crossfade_ms: int = 20
    source_path: Path | None = None
    source_width: int = 0
    source_height: int = 0
    has_audio: bool = True
    audio_track_count: int = 1


@dataclass(frozen=True)
class RenderSpec:
    input_path: Path
    output_path: Path
    archetype: str = "code-screen"
    preset: str = "1080p60"  # 1080p60 (default) | 1440p60 (optional) | 9x16_60fps
    burn_ass_path: Path | None = None
    lut_path: Path | None = None
    color: ColorGradeConfig = ColorGradeConfig()
    audio: AudioMasteringConfig = AudioMasteringConfig()
    source_width: int = 1920
    source_height: int = 1080
    has_audio: bool = True
    audio_track_count: int = 1
    clips: tuple[ClipSegmentSpec, ...] = ()
    trim_start_ms: int | None = None
    trim_end_ms: int | None = None
    short_layout: str = "single-face"
    short_crop_x: float = 0.5
    overlay_pngs: tuple[tuple[Path, int, int], ...] = ()
    portrait_backdrop: str = "blur"  # blur | black
    bgm_path: Path | None = None
    has_narration: bool = False


def _build_vcodec_args(caps: FFmpegCapabilities) -> list[str]:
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
    return ["-c:v", "libx264", "-preset", "medium", "-crf", "18"]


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
) -> list[str]:
    """Build landscape, portrait blurred-pillarbox, or 9:16 crash-proof scaling chains."""
    if spec.preset == "9x16_60fps":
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
        target_w, target_h = (
            (2560, 1440) if spec.preset == "1440p60" else (1080, 1920) if spec.preset == "9x16_60fps" else (1920, 1080)
        )
        scaler = "spline" if spec.archetype == "code-screen" else "lanczos"
        cas_strength = "0.35" if spec.archetype == "code-screen" else "0.25"
        color_expr = build_color_filter(spec.color, lut_path=spec.lut_path)
        is_gym = spec.archetype == "gym-workout"
        af_expr = build_gym_sfx_bed_filter(spec.audio) if is_gym else build_voice_master_filter(spec.audio)
        vcodec_args = _build_vcodec_args(caps)

        has_edl_clips = len(spec.clips) > 0 and spec.preset != "9x16_60fps"
        has_overlays = len(spec.overlay_pngs) > 0 and spec.preset != "9x16_60fps"
        has_bgm = spec.bgm_path is not None
        is_portrait_to_16_9 = spec.preset != "9x16_60fps" and spec.source_height > spec.source_width
        is_split_short = (
            spec.preset == "9x16_60fps"
            and spec.short_layout == "split-screen"
            and spec.source_width > spec.source_height
        )
        has_multitrack_audio = spec.has_audio and spec.audio_track_count >= 2
        needs_complex = (
            has_edl_clips or has_overlays or has_bgm or is_portrait_to_16_9 or is_split_short or has_multitrack_audio
        )

        pre_input_args: list[str] = []
        if spec.preset == "9x16_60fps" and spec.trim_start_ms is not None and spec.trim_end_ms is not None:
            start_s = max(0.0, spec.trim_start_ms / 1000.0)
            dur_s = max(0.5, (spec.trim_end_ms - spec.trim_start_ms) / 1000.0)
            pre_input_args = ["-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}"]

        if not needs_complex:
            vf_parts: list[str] = []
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

        # Complex filtergraph path: multi-input EDL concat + portrait pillarbox + overlays + BGM/mastered audio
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

        bgm_idx: int | None = None
        if has_bgm and spec.bgm_path is not None:
            bgm_idx = len(video_inputs)
            extra_inputs.extend(["-stream_loop", "-1", "-i", str(spec.bgm_path)])

        overlay_start_idx = len(video_inputs) + (1 if bgm_idx is not None else 0)
        for png_path, _ov_s, _ov_e in spec.overlay_pngs if has_overlays else ():
            extra_inputs.extend(["-i", str(png_path)])

        clips_have_audio = any(c.has_audio for c in spec.clips) if has_edl_clips else spec.has_audio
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
                    f"{crop_expr}{norm_expr},fps=60,setsar=1,format=yuv420p{v_tag}"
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
            v_cur = "[0:v]"
            a_cur = "[0:a]"
            if has_multitrack_audio:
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
                )
            )
            v_cur = "[v_scaled]"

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
        if bgm_idx is not None and clips_have_audio:
            if is_gym:
                fc_chains.extend(
                    build_gym_bgm_mix_chains(
                        spec.audio,
                        sfx_pad=a_cur,
                        bgm_pad=f"[{bgm_idx}:a]",
                        out_pad="[a_master]",
                        has_narration=spec.has_narration,
                    )
                )
            else:
                fc_chains.append(f"{a_cur}[{bgm_idx}:a]amix=inputs=2:duration=first:normalize=0,{af_expr}[a_master]")
            a_cur = "[a_master]"
            output_has_audio = True
        elif bgm_idx is not None:
            fc_chains.append(
                f"[{bgm_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,{build_voice_master_filter(spec.audio)}[a_master]"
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
            "-filter_complex",
            fc_expr,
            "-map",
            v_cur,
        ]
        if output_has_audio:
            args.extend(["-map", a_cur])
        else:
            args.append("-an")
        args.extend(
            [
                *vcodec_args,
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
