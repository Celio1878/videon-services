"""Lossless Open NLE exporters (.otio, DaVinci Resolve Free .fcpxml, Kdenlive .mlt) and SHA-256 packager."""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from app.models.schema import MediaAsset, OverlayElement, Project, TimelineClip, TimelineRevision


def _ms_to_frames(ms: int, fps: int = 60) -> int:
    return max(0, int(round((ms / 1000.0) * fps)))


def build_otio_dict(
    *,
    project: Project,
    revision: TimelineRevision,
    clips: list[TimelineClip],
    assets_by_id: dict[str, MediaAsset],
    overlays: list[OverlayElement],
) -> dict[str, Any]:
    """Build pure-Python OpenTimelineIO v1 dict preserving 60fps cuts, labels, speed, offsets, and markers."""
    fps = revision.target_fps or 60
    otio_clips: list[dict[str, Any]] = []
    for clip in clips:
        if not clip.enabled:
            continue
        asset = assets_by_id.get(clip.media_asset_id)
        src_url = Path(asset.source_path).as_uri() if asset else ""
        spd = max(0.25, float(getattr(clip, "speed", 1.0)))
        dur_frames = max(1, _ms_to_frames(int(round((clip.source_out_ms - clip.source_in_ms) / spd)), fps))
        start_frames = _ms_to_frames(clip.source_in_ms, fps)
        clip_label = (getattr(clip, "label", "") or "").strip()
        otio_name = f"{clip.track_name}_{clip_label}" if clip_label else f"{clip.track_name}_{clip.id[:8]}"
        otio_clips.append(
            {
                "OTIO_SCHEMA": "Clip.2",
                "name": otio_name[:120],
                "source_range": {
                    "OTIO_SCHEMA": "TimeRange.1",
                    "start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": start_frames, "rate": fps},
                    "duration": {"OTIO_SCHEMA": "RationalTime.1", "value": dur_frames, "rate": fps},
                },
                "media_reference": {
                    "OTIO_SCHEMA": "ExternalReference.1",
                    "target_url": src_url,
                },
                "metadata": {
                    "videon": {
                        "label": clip_label,
                        "zoom_scale": clip.zoom_scale,
                        "zoom_center_x": clip.zoom_center_x,
                        "zoom_center_y": clip.zoom_center_y,
                        "pip_corner": clip.pip_corner,
                        "speed": spd,
                        "transition_type": getattr(clip, "transition_type", "cut"),
                        "crossfade_ms": clip.crossfade_ms,
                    }
                },
            }
        )

    markers = [
        {
            "OTIO_SCHEMA": "Marker.2",
            "name": ov.title,
            "color": "ORANGE",
            "marked_range": {
                "OTIO_SCHEMA": "TimeRange.1",
                "start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": _ms_to_frames(ov.start_ms, fps), "rate": fps},
                "duration": {
                    "OTIO_SCHEMA": "RationalTime.1",
                    "value": max(1, _ms_to_frames(ov.end_ms - ov.start_ms, fps)),
                    "rate": fps,
                },
            },
        }
        for ov in overlays
    ]

    return {
        "OTIO_SCHEMA": "Timeline.1",
        "name": project.name,
        "global_start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": 0, "rate": fps},
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": [
                {
                    "OTIO_SCHEMA": "Track.1",
                    "name": "V1",
                    "kind": "Video",
                    "children": otio_clips,
                    "markers": markers,
                }
            ],
        },
        "metadata": {
            "videon": {
                "project_id": project.id,
                "revision_id": revision.id,
                "archetype": project.archetype,
                "target_resolution": project.target_resolution,
            }
        },
    }


def export_otio(
    *,
    project: Project,
    revision: TimelineRevision,
    clips: list[TimelineClip],
    assets_by_id: dict[str, MediaAsset],
    overlays: list[OverlayElement],
    out_path: Path,
) -> Path:
    """Export pure-Python OpenTimelineIO v1 JSON (`.otio`) preserving 60fps cuts, offsets, and markers."""
    doc = build_otio_dict(
        project=project,
        revision=revision,
        clips=clips,
        assets_by_id=assets_by_id,
        overlays=overlays,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return out_path


def parse_otio(path: Path) -> dict[str, Any]:
    """Parse and validate an exported `.otio` timeline."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if data.get("OTIO_SCHEMA") != "Timeline.1":
        raise ValueError("Invalid OTIO_SCHEMA")
    return data


def export_fcpxml(
    *,
    project: Project,
    revision: TimelineRevision,
    clips: list[TimelineClip],
    assets_by_id: dict[str, MediaAsset],
    out_path: Path,
    preset: str = "1080p60",
) -> Path:
    """Export DaVinci Resolve (Free)-ready FCPXML v1.10 at 1080p60 or 1440p60 using Python stdlib XML."""
    fps = revision.target_fps or 60
    is_1440 = preset == "1440p60"
    fmt_name = "FFVideoFormat1440p60" if is_1440 else "FFVideoFormat1080p60"
    w_str, h_str = ("2560", "1440") if is_1440 else ("1920", "1080")
    root = ET.Element("fcpxml", version="1.10")
    resources = ET.SubElement(root, "resources")
    ET.SubElement(
        resources,
        "format",
        id="r1",
        name=fmt_name,
        frameDuration=f"1/{fps}s",
        width=w_str,
        height=h_str,
    )

    asset_refs: dict[str, str] = {}
    for idx, (aid, asset) in enumerate(assets_by_id.items(), start=2):
        rid = f"r{idx}"
        asset_refs[aid] = rid
        ET.SubElement(
            resources,
            "asset",
            id=rid,
            name=Path(asset.source_path).name,
            src=Path(asset.source_path).as_uri(),
            hasVideo="0" if (asset.role == "bgm" or asset.width == 0) else "1",
            hasAudio="1",
            format="r1",
        )

    lib = ET.SubElement(root, "library")
    ev = ET.SubElement(lib, "event", name=project.name)
    proj_el = ET.SubElement(ev, "project", name=project.name)
    seq = ET.SubElement(proj_el, "sequence", format="r1", tcStart="0s", tcFormat="NDF")
    spine = ET.SubElement(seq, "spine")

    offset_frames = 0
    for clip in clips:
        if not clip.enabled:
            continue
        spd = max(0.25, float(getattr(clip, "speed", 1.0)))
        dur_frames = max(1, _ms_to_frames(int(round((clip.source_out_ms - clip.source_in_ms) / spd)), fps))
        in_frames = _ms_to_frames(clip.source_in_ms, fps)
        clip_label = (getattr(clip, "label", "") or "").strip()
        fcpxml_name = f"{clip.track_name}_{clip_label}" if clip_label else f"{clip.track_name}_{clip.id[:8]}"
        ET.SubElement(
            spine,
            "asset-clip",
            name=fcpxml_name[:120],
            ref=asset_refs.get(clip.media_asset_id, "r2"),
            offset=f"{offset_frames}/{fps}s",
            start=f"{in_frames}/{fps}s",
            duration=f"{dur_frames}/{fps}s",
            format="r1",
        )
        offset_frames += dur_frames

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def export_mlt(
    *,
    project: Project,
    revision: TimelineRevision,
    clips: list[TimelineClip],
    assets_by_id: dict[str, MediaAsset],
    out_path: Path,
    preset: str = "1080p60",
) -> Path:
    """Export Kdenlive-compatible MLT XML (`.mlt`) at 1080p60 or 1440p60 via Python stdlib (zero GPL linking)."""
    fps = revision.target_fps or 60
    is_1440 = preset == "1440p60"
    desc = "VideOn 1440p 60fps" if is_1440 else "VideOn 1080p 60fps"
    w_str, h_str = ("2560", "1440") if is_1440 else ("1920", "1080")
    mlt = ET.Element("mlt", LC_NUMERIC="C", version="7.0.0", title=project.name)
    ET.SubElement(
        mlt,
        "profile",
        description=desc,
        width=w_str,
        height=h_str,
        progressive="1",
        sample_aspect_num="1",
        sample_aspect_den="1",
        display_aspect_num="16",
        display_aspect_den="9",
        frame_rate_num=str(fps),
        frame_rate_den="1",
        colorspace="709",
    )

    prod_ids: dict[str, str] = {}
    for idx, (aid, asset) in enumerate(assets_by_id.items()):
        pid = f"producer_{idx}"
        prod_ids[aid] = pid
        prod = ET.SubElement(mlt, "producer", id=pid)
        prop = ET.SubElement(prod, "property", name="resource")
        prop.text = asset.source_path

    playlist = ET.SubElement(mlt, "playlist", id="playlist_v1")
    for clip in clips:
        if not clip.enabled:
            continue
        spd = max(0.25, float(getattr(clip, "speed", 1.0)))
        in_f = _ms_to_frames(clip.source_in_ms, fps)
        eff_dur_ms = int(round((clip.source_out_ms - clip.source_in_ms) / spd))
        out_f = max(in_f, _ms_to_frames(clip.source_in_ms + eff_dur_ms, fps) - 1)
        entry_el = ET.SubElement(
            playlist,
            "entry",
            producer=prod_ids.get(clip.media_asset_id, "producer_0"),
        )
        entry_el.set("in", str(in_f))
        entry_el.set("out", str(out_f))

    tractor = ET.SubElement(mlt, "tractor", id="main_tractor")
    ET.SubElement(tractor, "track", producer="playlist_v1")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(mlt).write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def write_delivery_manifest(delivery_dir: Path, *, ignore_relpaths: set[str] | None = None) -> Path:
    """Compute SHA-256 checksums for every exported artifact in `delivery_dir`."""
    entries: dict[str, dict[str, Any]] = {}
    ignored = ignore_relpaths or set()
    for path in sorted(delivery_dir.rglob("*")):
        if not path.is_file() or path.name == "manifest.sha256.json":
            continue
        rel = path.relative_to(delivery_dir).as_posix()
        if rel in ignored:
            continue
        h = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        entries[rel] = {
            "sha256": h.hexdigest(),
            "size_bytes": path.stat().st_size,
        }
    manifest_path = delivery_dir / "manifest.sha256.json"
    manifest_path.write_text(json.dumps({"artifacts": entries}, indent=2), encoding="utf-8")
    return manifest_path
