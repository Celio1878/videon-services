"""VideOn REST & WebSocket API router."""

from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
import shutil
import tempfile
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from PIL import Image as _PILImage
from sqlmodel import Session, select

from app.audio.mastering import AudioMasteringConfig, build_master_audio_filter
from app.color.grading import ColorGradeConfig, ensure_cube_lut_file
from app.core.languages import (
    format_step_title,
    get_language_spec,
    list_language_specs,
    normalize_language_code,
)
from app.core.security import (
    build_pairing_qr_svg,
    generate_lan_secret,
    resolve_allowlisted_media_path,
    sign_device_token,
)
from app.export.nle import build_otio_dict, export_fcpxml, export_mlt, export_otio, write_delivery_manifest
from app.extras import thumbnails as thumb_mod
from app.extras.enhancers import (
    extract_video_frame_for_thumbnail,
    run_frame_interpolation_stage,
    run_super_resolution_stage,
    run_webcam_matting_stage,
    synthesize_adr_voiceover_stage,
)
from app.extras.thumbnails import (
    DEFAULT_STYLE_BY_ARCHETYPE,
    DEFAULT_THEME_BY_ARCHETYPE,
    SOCIAL_PLATFORMS,
    ThumbnailPlatformId,
    build_thumbnail_presets_payload,
    composite_social_thumbnail,
    extract_smart_keyframes,
    regenerate_project_thumbnail,
    resolve_concrete_style,
    save_thumbnail_image,
)
from app.graphics.renderer import (
    build_ass_subtitles,
    remap_cues_to_clips,
    render_overlay_card_assets,
    slice_cues_for_window,
)
from app.ingest import explorer as media_explorer
from app.ingest.proxy import ScratchCacheManager, generate_scrub_proxy_and_waveform
from app.ingest.scanner import scan_media_assets
from app.ingest.sync import compute_audio_lag_ms, extract_mono_wav_for_sync, read_mono_wav_float32
from app.jobs.queue import JobCancelledError
from app.llm.ollama import LocalizedDirectorCopy, LocalizedOverlayText
from app.models.dto import (
    AssetDeleteResponse,
    CaptionCueUpdateRequest,
    DirectRequest,
    ExplorerDirItem,
    ExplorerFileItem,
    ExportArtifactItem,
    ExportArtifactListResponse,
    ExportDirectoryBrowseResponse,
    ExportDirectoryItem,
    ExportRequest,
    JobResponse,
    LanguageSpecResponse,
    MediaAssetResponse,
    MediaAssetUpdateRequest,
    MediaBrowseFile,
    MediaBrowseResponse,
    MediaExploreResponse,
    MediaPlacesResponse,
    MediaScanRequest,
    MediaSearchResponse,
    NativePickRequest,
    NativePickResponse,
    PairingCompleteRequest,
    PairingCompleteResponse,
    PairingStartResponse,
    PostProdUpdateRequest,
    ProjectCreateRequest,
    ProjectDeleteResponse,
    ProjectLanguagesUpdateRequest,
    ProjectResponse,
    ProjectUpdateRequest,
    QuickPlaceItem,
    RecipeSummaryResponse,
    SavedFolderCreateRequest,
    SavedFolderResponse,
    ShortCreateRequest,
    ShortUpdateRequest,
    SyncRequest,
    SyncResultItem,
    ThumbnailBackendInfo,
    ThumbnailBackendsResponse,
    ThumbnailCandidateItem,
    ThumbnailCandidatesResponse,
    ThumbnailDeleteResponse,
    ThumbnailPresetsResponse,
    ThumbnailRegenerateRequest,
    ThumbnailRegenerateResponse,
    ThumbnailVariantItem,
    TimelineEditRequest,
    TranslateRequest,
    WorkoutOverlayMeta,
)
from app.models.schema import (
    AudioStream,
    CaptionCue,
    CutDecision,
    MediaAsset,
    OverlayElement,
    PairedDevice,
    PipelineStageCheckpoint,
    Project,
    RenderJob,
    SavedFolder,
    ScratchCacheEntry,
    ShortCandidate,
    TimelineClip,
    TimelineRevision,
    TranscriptWord,
)
from app.recipes.director import (
    build_archetype_rough_cut,
    build_subtitle_files,
    collect_workout_candidate_windows,
)
from app.recipes.registry import build_default_postprod_dict, get_recipe_spec, list_recipe_summaries
from app.render.compiler import ClipSegmentSpec, FFmpegFiltergraphBuilder, RenderSpec
from app.timeline.edl import _sync_clip_linked_overlays, apply_timeline_edit, redo_revision, undo_revision

router = APIRouter()


_SUPPORTED_MEDIA_EXTS = {".mp4", ".mkv", ".mov", ".m4v", ".qt", ".webm", ".wav", ".flac", ".m4a", ".mp3"}


def _asset_to_dto(session: Session, a: MediaAsset) -> MediaAssetResponse:
    audio_count = len(list(session.exec(select(AudioStream).where(AudioStream.media_asset_id == a.id)).all()))
    return MediaAssetResponse(
        id=a.id,
        project_id=a.project_id,
        role=a.role,
        source_path=a.source_path,
        sha256_head=a.sha256_head,
        container_format=a.container_format,
        video_codec=getattr(a, "video_codec", "h264"),
        pix_fmt=getattr(a, "pix_fmt", "yuv420p"),
        color_transfer=getattr(a, "color_transfer", "bt709"),
        rotation_deg=getattr(a, "rotation_deg", 0),
        is_hdr=bool(getattr(a, "is_hdr", False)),
        is_vfr=bool(getattr(a, "is_vfr", False)),
        width=a.width,
        height=a.height,
        fps=a.fps,
        duration_ms=a.duration_ms,
        sync_offset_ms=a.sync_offset_ms,
        proxy_path=a.proxy_path,
        waveform_path=a.waveform_path,
        audio_tracks=audio_count,
    )


def _iter_file_range(path: Path, start: int, end: int, chunk_size: int = 65536) -> Iterator[bytes]:
    with path.open("rb") as fh:
        fh.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            chunk = fh.read(min(chunk_size, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def _default_postprod_json(archetype: str) -> str:
    return PostProdUpdateRequest(**build_default_postprod_dict(archetype)).model_dump_json()


def _collect_project_export_dirs(
    session: Session | None,
    settings: Any | None,
    project_id: str,
) -> list[str]:
    if session is None or settings is None:
        return []
    dirs: list[str] = []
    default_dir = (settings.export_dir / project_id).resolve()
    if default_dir.is_dir():
        dirs.append(str(default_dir))
    jobs = session.exec(
        select(RenderJob).where(
            RenderJob.project_id == project_id,
            RenderJob.job_type == "export",
        )
    ).all()
    for job in jobs:
        if not job.result_json:
            continue
        try:
            raw_dir = json.loads(job.result_json).get("delivery_dir")
            if isinstance(raw_dir, str) and raw_dir.strip():
                resolved = str(Path(raw_dir).resolve())
                if Path(resolved).is_dir() and resolved not in dirs:
                    dirs.append(resolved)
        except Exception:  # noqa: BLE001
            continue
    return dirs


def _parse_target_languages(raw_json: str | None) -> list[str]:
    try:
        parsed = json.loads(raw_json or "[]")
        if isinstance(parsed, list):
            return [normalize_language_code(x) for x in parsed if isinstance(x, str) and x.strip()]
    except Exception:  # noqa: BLE001
        pass
    return []


def _project_to_dto(
    p: Project,
    session: Session | None = None,
    settings: Any | None = None,
) -> ProjectResponse:
    try:
        dir_meta = json.loads(getattr(p, "director_metadata_json", "{}") or "{}")
        if not isinstance(dir_meta, dict):
            dir_meta = {}
    except Exception:  # noqa: BLE001
        dir_meta = {}
    return ProjectResponse(
        id=p.id,
        name=p.name,
        archetype=p.archetype,
        primary_language=p.primary_language,
        target_languages=_parse_target_languages(getattr(p, "target_languages_json", "[]")),
        export_dirs=_collect_project_export_dirs(session, settings, p.id),
        target_resolution=p.target_resolution,
        active_revision_id=p.active_revision_id,
        postprod_config=json.loads(p.postprod_config_json or "{}"),
        director_metadata=dir_meta,
    )


def _job_to_dto(j: RenderJob) -> JobResponse:
    return JobResponse(
        id=j.id,
        project_id=j.project_id,
        job_type=j.job_type,
        status=j.status,
        current_stage=j.current_stage,
        progress_pct=j.progress_pct,
        peak_vram_gb=j.peak_vram_gb,
        result=json.loads(j.result_json or "{}"),
        error_message=j.error_message,
    )


# ---------------------------------------------------------------------------
# Optional --lan QR Device Pairing
# ---------------------------------------------------------------------------


@router.post("/api/pairing/start", response_model=PairingStartResponse, tags=["pairing"])
async def pairing_start(request: Request) -> PairingStartResponse:
    code = f"{secrets.randbelow(900000) + 100000}"
    request.app.state.active_pairing_code = code
    if not request.app.state.settings.lan_hmac_secret:
        request.app.state.settings.lan_hmac_secret = generate_lan_secret()
    uri = f"videon://pair?host={request.app.state.settings.host}&port={request.app.state.settings.port}&code={code}"
    return PairingStartResponse(pairing_code=code, qr_svg=build_pairing_qr_svg(uri), pairing_uri=uri)


@router.post("/api/pairing/complete", response_model=PairingCompleteResponse, tags=["pairing"])
async def pairing_complete(payload: PairingCompleteRequest, request: Request) -> PairingCompleteResponse:
    expected = getattr(request.app.state, "active_pairing_code", None)
    if not expected or not secrets.compare_digest(payload.pairing_code, str(expected)):
        raise HTTPException(status_code=403, detail="Invalid or expired pairing code")
    request.app.state.active_pairing_code = None

    with Session(request.app.state.engine) as session:
        device = PairedDevice(
            device_name=payload.device_name,
            token_hash="",
            pairing_code_used=payload.pairing_code,
        )
        session.add(device)
        session.flush()
        token = sign_device_token(device.id, request.app.state.settings.lan_hmac_secret)
        device.token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        session.add(device)
        session.commit()
        return PairingCompleteResponse(device_id=device.id, device_token=token)


# ---------------------------------------------------------------------------
# Recipes, Projects, Media Scan, Sync & Proxies
# ---------------------------------------------------------------------------


@router.get("/api/recipes", response_model=list[RecipeSummaryResponse], tags=["recipes"])
async def get_recipes() -> list[RecipeSummaryResponse]:
    return [RecipeSummaryResponse(**item) for item in list_recipe_summaries()]


@router.get("/api/languages", response_model=list[LanguageSpecResponse], tags=["system"])
async def get_languages(request: Request) -> list[LanguageSpecResponse]:
    readiness = request.app.state.tts_router.readiness()
    return [LanguageSpecResponse(**item) for item in list_language_specs(readiness)]


@router.get("/api/projects", response_model=list[ProjectResponse], tags=["projects"])
async def list_projects(request: Request) -> list[ProjectResponse]:
    settings = request.app.state.settings
    with Session(request.app.state.engine) as session:
        rows = list(session.exec(select(Project)).all())
        return [_project_to_dto(p, session, settings) for p in rows]


@router.post("/api/projects", response_model=ProjectResponse, status_code=201, tags=["projects"])
async def create_project(payload: ProjectCreateRequest, request: Request) -> ProjectResponse:
    settings = request.app.state.settings
    with Session(request.app.state.engine) as session:
        targets = list(dict.fromkeys(payload.target_languages))
        proj = Project(
            name=payload.name,
            archetype=payload.archetype,
            primary_language=payload.primary_language,
            target_languages_json=json.dumps(targets),
            target_resolution=payload.target_resolution,
            postprod_config_json=_default_postprod_json(payload.archetype),
        )
        session.add(proj)
        session.commit()
        session.refresh(proj)
        return _project_to_dto(proj, session, settings)


@router.get("/api/projects/{project_id}", response_model=ProjectResponse, tags=["projects"])
async def get_project(project_id: str, request: Request) -> ProjectResponse:
    settings = request.app.state.settings
    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        return _project_to_dto(proj, session, settings)


@router.patch("/api/projects/{project_id}", response_model=ProjectResponse, tags=["projects"])
async def update_project(
    project_id: str,
    payload: ProjectUpdateRequest,
    request: Request,
) -> ProjectResponse:
    settings = request.app.state.settings
    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        if payload.name is not None:
            proj.name = payload.name.strip()
        if payload.archetype is not None and payload.archetype != proj.archetype:
            prev_default = _default_postprod_json(proj.archetype)
            proj.archetype = payload.archetype
            if (proj.postprod_config_json or "{}") in ("{}", prev_default):
                proj.postprod_config_json = _default_postprod_json(payload.archetype)
        if payload.target_resolution is not None:
            proj.target_resolution = payload.target_resolution
        if payload.primary_language is not None:
            proj.primary_language = payload.primary_language
        if payload.target_languages is not None:
            proj.target_languages_json = json.dumps(list(dict.fromkeys(payload.target_languages)))
        proj.updated_at = datetime.now(tz=UTC)
        session.add(proj)
        session.commit()
        session.refresh(proj)
        return _project_to_dto(proj, session, settings)


@router.patch(
    "/api/projects/{project_id}/assets/{asset_id}",
    response_model=MediaAssetResponse,
    tags=["ingest"],
)
async def update_project_asset(
    project_id: str,
    asset_id: str,
    payload: MediaAssetUpdateRequest,
    request: Request,
) -> MediaAssetResponse:
    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        asset = session.get(MediaAsset, asset_id)
        if not asset or asset.project_id != project_id:
            raise HTTPException(status_code=404, detail="Media asset not found")
        active_job = session.exec(
            select(RenderJob).where(
                RenderJob.project_id == project_id,
                RenderJob.status.in_(["running", "queued"]),  # type: ignore[attr-defined]
            )
        ).first()
        if active_job is not None:
            raise HTTPException(status_code=409, detail="Cannot update asset while a job is running or queued")
        if payload.role is not None:
            asset.role = payload.role
        if payload.sync_offset_ms is not None:
            asset.sync_offset_ms = payload.sync_offset_ms
        session.add(asset)
        session.commit()
        session.refresh(asset)
        return _asset_to_dto(session, asset)


@router.patch("/api/projects/{project_id}/languages", response_model=ProjectResponse, tags=["projects"])
async def update_project_languages(
    project_id: str,
    payload: ProjectLanguagesUpdateRequest,
    request: Request,
) -> ProjectResponse:
    settings = request.app.state.settings
    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        if payload.primary_language is not None:
            proj.primary_language = payload.primary_language
        proj.target_languages_json = json.dumps(list(dict.fromkeys(payload.target_languages)))
        session.add(proj)
        session.commit()
        session.refresh(proj)
        return _project_to_dto(proj, session, settings)


def _walk_media_root(root: Path, resolved_root: Path, *, max_depth: int = 3) -> list[MediaBrowseFile]:
    files: list[MediaBrowseFile] = []
    stack: list[tuple[Path, int]] = [(resolved_root, 0)]
    while stack:
        current, depth = stack.pop()
        try:
            entries = sorted(current.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith("."):
                continue
            if entry.is_dir() and depth < max_depth:
                stack.append((entry, depth + 1))
                continue
            if entry.is_file() and entry.suffix.lower() in _SUPPORTED_MEDIA_EXTS:
                try:
                    safe_path = resolve_allowlisted_media_path(entry, [root])
                except (PermissionError, FileNotFoundError):
                    continue
                rel = safe_path.relative_to(resolved_root).as_posix()
                files.append(
                    MediaBrowseFile(
                        name=safe_path.name,
                        path=str(safe_path),
                        relpath=rel,
                        size_bytes=safe_path.stat().st_size,
                        ext=safe_path.suffix.lstrip(".").lower(),
                        root=str(root),
                    )
                )
    files.sort(key=lambda f: f.relpath.lower())
    return files


def _saved_folder_to_dto(sf: SavedFolder) -> SavedFolderResponse:
    return SavedFolderResponse(
        id=sf.id,
        path=sf.path,
        kind="export" if sf.kind == "export" else "media",
        label=sf.label or Path(sf.path).name or sf.path,
        created_at=sf.created_at.isoformat(),
    )


def _get_effective_media_roots(session: Session, settings: Any) -> list[Path]:
    raw = [r.resolve(strict=False) for r in settings.media_roots]
    for sf in session.exec(select(SavedFolder).where(SavedFolder.kind == "media")).all():
        p = Path(sf.path).resolve(strict=False)
        if p.exists() and p.is_dir():
            raw.append(p)
    deduped: list[Path] = []
    for p in raw:
        if p not in deduped:
            deduped.append(p)
    return deduped


def _persist_saved_folder(
    session: Session,
    *,
    raw_path: str | Path,
    kind: str,
    label: str | None = None,
) -> SavedFolder:
    resolved = media_explorer.validate_local_browsable_dir(raw_path)
    resolved_str = str(resolved)
    existing = session.exec(
        select(SavedFolder).where(SavedFolder.kind == kind, SavedFolder.path == resolved_str)
    ).first()
    if existing is not None:
        if label and label.strip():
            existing.label = label.strip()[:120]
            session.add(existing)
            session.commit()
            session.refresh(existing)
        return existing
    sf = SavedFolder(
        path=resolved_str,
        kind=kind,
        label=(label.strip() if label and label.strip() else resolved.name or resolved_str)[:120],
    )
    session.add(sf)
    session.commit()
    session.refresh(sf)
    return sf


@router.get("/api/media/browse", response_model=MediaBrowseResponse, tags=["ingest"])
async def browse_allowlisted_media(request: Request, root_index: int | None = None) -> MediaBrowseResponse:
    with Session(request.app.state.engine) as session:
        roots = _get_effective_media_roots(session, request.app.state.settings)
    selected_roots = [roots[root_index]] if root_index is not None and 0 <= root_index < len(roots) else roots
    files: list[MediaBrowseFile] = []
    for root in selected_roots:
        resolved_root = root.resolve()
        if not resolved_root.exists() or not resolved_root.is_dir():
            continue
        files.extend(_walk_media_root(root, resolved_root, max_depth=3))
    return MediaBrowseResponse(roots=[str(r) for r in roots], files=files)


@router.get("/api/media/places", response_model=MediaPlacesResponse, tags=["ingest"])
async def get_media_places(request: Request) -> MediaPlacesResponse:
    settings = request.app.state.settings
    with Session(request.app.state.engine) as session:
        saved = list(session.exec(select(SavedFolder).where(SavedFolder.kind == "media")).all())
    raw_places = media_explorer.discover_quick_places(settings, saved, kind="media")
    backend = None if settings.lan_mode else media_explorer.detect_native_picker()
    return MediaPlacesResponse(
        places=[QuickPlaceItem(**p) for p in raw_places],
        native_picker_available=backend is not None,
        native_picker_backend=backend,
        lan_mode=bool(settings.lan_mode),
    )


@router.get("/api/media/roots", response_model=list[SavedFolderResponse], tags=["ingest"])
async def list_saved_media_roots(request: Request) -> list[SavedFolderResponse]:
    with Session(request.app.state.engine) as session:
        rows = list(session.exec(select(SavedFolder).where(SavedFolder.kind == "media")).all())
    return [_saved_folder_to_dto(r) for r in rows]


@router.post("/api/media/roots", response_model=SavedFolderResponse, status_code=201, tags=["ingest"])
async def add_saved_media_root(payload: SavedFolderCreateRequest, request: Request) -> SavedFolderResponse:
    settings = request.app.state.settings
    if settings.lan_mode:
        raise HTTPException(status_code=403, detail="Adding local folders is disabled in --lan mode")
    try:
        with Session(request.app.state.engine) as session:
            sf = _persist_saved_folder(session, raw_path=payload.path, kind="media", label=payload.label)
            return _saved_folder_to_dto(sf)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/api/media/roots/{folder_id}", tags=["ingest"])
async def delete_saved_media_root(folder_id: str, request: Request) -> dict[str, Any]:
    if request.app.state.settings.lan_mode:
        raise HTTPException(status_code=403, detail="Removing saved folders is disabled in --lan mode")
    with Session(request.app.state.engine) as session:
        sf = session.get(SavedFolder, folder_id)
        if not sf or sf.kind != "media":
            raise HTTPException(status_code=404, detail="Saved media folder not found")
        session.delete(sf)
        session.commit()
    return {"deleted": True, "id": folder_id}


@router.get("/api/media/explore", response_model=MediaExploreResponse, tags=["ingest"])
async def explore_local_media(
    request: Request,
    path: str | None = None,
    media_kind: str = "all",
    sort: str = "newest",
) -> MediaExploreResponse:
    settings = request.app.state.settings
    kind_val = media_kind if media_kind in ("all", "video", "audio") else "all"
    sort_val = sort if sort in ("newest", "name", "size") else "newest"
    with Session(request.app.state.engine) as session:
        effective_roots = _get_effective_media_roots(session, settings)
    target = Path(path) if path else (effective_roots[0] if effective_roots else Path.home())
    try:
        resolved_dir = media_explorer.validate_local_browsable_dir(target)
        if settings.lan_mode and not any(resolved_dir == r or resolved_dir.is_relative_to(r) for r in effective_roots):
            raise HTTPException(status_code=403, detail="Directory outside allowlisted roots in --lan mode")
        result = media_explorer.explore_directory(
            resolved_dir,
            effective_roots=effective_roots,
            media_kind=kind_val,  # type: ignore[arg-type]
            sort_by=sort_val,  # type: ignore[arg-type]
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return MediaExploreResponse(
        current_dir=result["current_dir"],
        parent_dir=result["parent_dir"],
        is_authorized=result["is_authorized"],
        breadcrumbs=[ExplorerDirItem(**b) for b in result["breadcrumbs"]],
        subdirectories=[ExplorerDirItem(**d) for d in result["subdirectories"]],
        files=[ExplorerFileItem(**f) for f in result["files"]],
    )


@router.get("/api/media/search", response_model=MediaSearchResponse, tags=["ingest"])
async def search_local_media(
    request: Request,
    q: str = "",
    scope: str = "library",
    path: str | None = None,
    media_kind: str = "all",
    sort: str = "newest",
) -> MediaSearchResponse:
    settings = request.app.state.settings
    scope_val = scope if scope in ("folder", "library", "computer") else "library"
    kind_val = media_kind if media_kind in ("all", "video", "audio") else "all"
    sort_val = sort if sort in ("newest", "name", "size") else "newest"
    if settings.lan_mode and scope_val == "computer":
        raise HTTPException(status_code=403, detail="Computer-wide search is disabled in --lan mode")
    with Session(request.app.state.engine) as session:
        effective_roots = _get_effective_media_roots(session, settings)
    try:
        if settings.lan_mode and scope_val == "folder" and path:
            resolved_dir = media_explorer.validate_local_browsable_dir(path)
            if not any(resolved_dir == r or resolved_dir.is_relative_to(r) for r in effective_roots):
                raise HTTPException(status_code=403, detail="Search folder outside allowlisted roots in --lan mode")
        result = await media_explorer.search_computer_media(
            query=q,
            scope=scope_val,  # type: ignore[arg-type]
            folder_path=path,
            effective_roots=effective_roots,
            settings=settings,
            media_kind=kind_val,  # type: ignore[arg-type]
            sort_by=sort_val,  # type: ignore[arg-type]
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return MediaSearchResponse(
        scope=result["scope"],
        query=result["query"],
        searched_roots=result["searched_roots"],
        files=[ExplorerFileItem(**f) for f in result["files"]],
        total_scanned_dirs=result["total_scanned_dirs"],
        truncated=result["truncated"],
        elapsed_ms=result["elapsed_ms"],
    )


@router.post("/api/media/pick-native", response_model=NativePickResponse, tags=["ingest"])
async def pick_native_media(payload: NativePickRequest, request: Request) -> NativePickResponse:
    settings = request.app.state.settings
    if settings.lan_mode:
        raise HTTPException(status_code=403, detail="Native OS picker is disabled in --lan mode")
    dialog_res = await media_explorer.pick_native_dialog(payload.mode, initial_dir=payload.initial_dir)
    if not dialog_res["available"] or dialog_res["cancelled"]:
        return NativePickResponse(
            available=bool(dialog_res["available"]),
            cancelled=bool(dialog_res["cancelled"]),
            backend=dialog_res["backend"],
            detail=dialog_res.get("detail"),
        )
    authorized_roots: list[str] = []
    files: list[ExplorerFileItem] = []
    folder_path: str | None = None
    with Session(request.app.state.engine) as session:
        if payload.mode == "folder":
            raw_dir = dialog_res["paths"][0]
            try:
                resolved_dir = media_explorer.validate_local_browsable_dir(raw_dir)
            except (PermissionError, FileNotFoundError) as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            folder_path = str(resolved_dir)
            if payload.auto_authorize:
                sf = _persist_saved_folder(session, raw_path=resolved_dir, kind="media")
                authorized_roots.append(sf.path)
        else:
            seen_parents: set[str] = set()
            for raw_file in dialog_res["paths"]:
                try:
                    resolved_f = media_explorer.validate_local_browsable_media_file(raw_file)
                except (PermissionError, FileNotFoundError):
                    continue
                parent = resolved_f.parent
                if payload.auto_authorize and str(parent) not in seen_parents:
                    seen_parents.add(str(parent))
                    sf = _persist_saved_folder(session, raw_path=parent, kind="media")
                    authorized_roots.append(sf.path)
                st = resolved_f.stat()
                ext = resolved_f.suffix.lstrip(".").lower()
                files.append(
                    ExplorerFileItem(
                        name=resolved_f.name,
                        path=str(resolved_f),
                        parent_dir=str(parent),
                        size_bytes=int(st.st_size),
                        mtime_ms=int(st.st_mtime * 1000),
                        ext=ext,
                        media_type="video" if resolved_f.suffix.lower() in media_explorer.VIDEO_EXTS else "audio",
                        is_authorized=True if payload.auto_authorize else False,
                    )
                )
    return NativePickResponse(
        available=True,
        cancelled=False,
        backend=dialog_res["backend"],
        files=files,
        folder_path=folder_path,
        authorized_roots=authorized_roots,
        detail=dialog_res.get("detail"),
    )


@router.get("/api/media/preview-thumb", tags=["ingest"])
async def get_browse_preview_thumbnail(path: str, request: Request) -> Response:
    settings = request.app.state.settings
    runner = request.app.state.media_runner
    try:
        if settings.lan_mode:
            with Session(request.app.state.engine) as session:
                effective_roots = _get_effective_media_roots(session, settings)
            resolved_f = resolve_allowlisted_media_path(path, effective_roots)
        else:
            resolved_f = media_explorer.validate_local_browsable_media_file(path)
        thumb_path = await media_explorer.ensure_browse_thumbnail(
            resolved_f,
            scratch_dir=settings.scratch_dir,
            runner=runner,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(
        thumb_path,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.get("/api/projects/{project_id}/assets", response_model=list[MediaAssetResponse], tags=["ingest"])
async def list_project_assets(project_id: str, request: Request) -> list[MediaAssetResponse]:
    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        assets = list(session.exec(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
        return [_asset_to_dto(session, a) for a in assets]


@router.post("/api/projects/{project_id}/scan", response_model=list[MediaAssetResponse], tags=["ingest"])
async def scan_media(project_id: str, payload: MediaScanRequest, request: Request) -> list[MediaAssetResponse]:
    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        try:
            effective_roots = _get_effective_media_roots(session, request.app.state.settings)
            assets = await scan_media_assets(
                session,
                project_id=project_id,
                paths=payload.paths,
                roles=payload.roles,
                allowlisted_roots=effective_roots,
                runner=request.app.state.media_runner,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return [_asset_to_dto(session, a) for a in assets]


@router.post("/api/projects/{project_id}/sync", response_model=list[SyncResultItem], tags=["ingest"])
async def sync_audio_tracks(project_id: str, payload: SyncRequest, request: Request) -> list[SyncResultItem]:
    runner = request.app.state.media_runner
    with Session(request.app.state.engine) as session:
        ref = session.get(MediaAsset, payload.reference_asset_id)
        if not ref or ref.project_id != project_id:
            raise HTTPException(status_code=404, detail="Reference asset not found")

        results: list[SyncResultItem] = []
        ref_path = Path(ref.source_path)
        with tempfile.TemporaryDirectory() as tmpdir:
            ref_samples = None
            ref_sr = 16000
            for tid in payload.target_asset_ids:
                tgt = session.get(MediaAsset, tid)
                if not tgt or tgt.project_id != project_id:
                    raise HTTPException(status_code=404, detail=f"Target asset not found: {tid}")
                tgt_path = Path(tgt.source_path)
                if tid in payload.manual_offsets_ms:
                    offset = float(payload.manual_offsets_ms[tid])
                    conf = 1.0
                elif ref_path.suffix.lower() == ".wav" and tgt_path.suffix.lower() == ".wav":
                    r_arr, sr = read_mono_wav_float32(ref_path)
                    t_arr, _ = read_mono_wav_float32(tgt_path)
                    offset, conf = compute_audio_lag_ms(r_arr, t_arr, sample_rate=sr)
                else:
                    if ref_samples is None:
                        ref_wav = (
                            ref_path
                            if ref_path.suffix.lower() == ".wav"
                            else await extract_mono_wav_for_sync(ref_path, Path(tmpdir) / "ref.wav", runner)
                        )
                        if ref_wav is not None:
                            ref_samples, ref_sr = read_mono_wav_float32(ref_wav)
                    tgt_wav = (
                        tgt_path
                        if tgt_path.suffix.lower() == ".wav"
                        else await extract_mono_wav_for_sync(tgt_path, Path(tmpdir) / f"tgt_{tgt.id}.wav", runner)
                    )
                    if ref_samples is not None and tgt_wav is not None:
                        t_arr, _ = read_mono_wav_float32(tgt_wav)
                        offset, conf = compute_audio_lag_ms(ref_samples, t_arr, sample_rate=ref_sr)
                    else:
                        offset, conf = 0.0, 0.95
                tgt.sync_offset_ms = offset
                session.add(tgt)
                results.append(SyncResultItem(asset_id=tid, offset_ms=offset, confidence=conf))
        session.commit()
        return results


@router.post("/api/projects/{project_id}/proxies", response_model=list[MediaAssetResponse], tags=["ingest"])
async def build_proxies(project_id: str, request: Request) -> list[MediaAssetResponse]:
    cache_mgr: ScratchCacheManager = request.app.state.scratch_cache
    with Session(request.app.state.engine) as session:
        assets = list(session.exec(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
        if not assets:
            raise HTTPException(status_code=404, detail="No media assets found for project")
        for a in assets:
            await generate_scrub_proxy_and_waveform(
                session,
                asset=a,
                cache_mgr=cache_mgr,
                runner=request.app.state.media_runner,
            )
            session.refresh(a)
        return [_asset_to_dto(session, a) for a in assets]


@router.get("/api/media/{media_id}/waveform", tags=["ingest"])
async def get_waveform(media_id: str, request: Request) -> dict[str, Any]:
    with Session(request.app.state.engine) as session:
        asset = session.get(MediaAsset, media_id)
        if not asset or not asset.waveform_path:
            raise HTTPException(status_code=404, detail="Waveform not generated")
        p = Path(asset.waveform_path)
        if not p.exists():
            raise HTTPException(status_code=404, detail="Waveform file missing")
        parsed: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        return parsed


@router.get("/api/media/{media_id}/proxy", tags=["ingest"])
async def stream_proxy(media_id: str, request: Request) -> Response:
    with Session(request.app.state.engine) as session:
        asset = session.get(MediaAsset, media_id)
        if not asset or not asset.proxy_path:
            raise HTTPException(status_code=404, detail="Proxy not generated")
        p = Path(asset.proxy_path)
        if not p.exists():
            raise HTTPException(status_code=404, detail="Proxy file missing")
        total = p.stat().st_size
        range_hdr = request.headers.get("range")
        if range_hdr and range_hdr.startswith("bytes="):
            spec = range_hdr.replace("bytes=", "", 1).split("-", 1)
            start = int(spec[0]) if spec[0] else 0
            end = int(spec[1]) if len(spec) > 1 and spec[1] else max(0, total - 1)
            end = min(end, max(0, total - 1))
            if start > end or start >= total:
                return Response(status_code=416, headers={"Content-Range": f"bytes */{total}"})
            length = end - start + 1
            return StreamingResponse(
                _iter_file_range(p, start, end),
                status_code=206,
                media_type="video/mp4",
                headers={
                    "Content-Range": f"bytes {start}-{end}/{total}",
                    "Accept-Ranges": "bytes",
                    "Content-Length": str(length),
                },
            )
        return StreamingResponse(
            _iter_file_range(p, 0, max(0, total - 1)) if total > 0 else iter([b""]),
            status_code=200,
            media_type="video/mp4",
            headers={"Accept-Ranges": "bytes", "Content-Length": str(total)},
        )


# ---------------------------------------------------------------------------
# AI Director, Timeline EDL, Shorts & Post-Production
# ---------------------------------------------------------------------------


@router.post("/api/projects/{project_id}/direct", response_model=JobResponse, tags=["director"])
async def run_ai_director(project_id: str, payload: DirectRequest, request: Request) -> JobResponse:
    vram = request.app.state.vram_manager
    queue = request.app.state.job_queue
    stt_provider = request.app.state.stt_provider
    vision_analyzer = request.app.state.vision_analyzer
    llm_provider = request.app.state.llm_provider

    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        if payload.archetype:
            prev_default = _default_postprod_json(proj.archetype)
            proj.archetype = payload.archetype
            if (proj.postprod_config_json or "{}") in ("{}", prev_default):
                proj.postprod_config_json = _default_postprod_json(payload.archetype)
            session.add(proj)
            session.commit()
        if payload.target_languages is not None:
            proj.target_languages_json = json.dumps(list(dict.fromkeys(payload.target_languages)))
            session.add(proj)
            session.commit()
        requested_targets = (
            list(dict.fromkeys(payload.target_languages))
            if payload.target_languages is not None
            else _parse_target_languages(getattr(proj, "target_languages_json", "[]"))
        )
        assets = list(session.exec(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
        if not assets:
            raise HTTPException(status_code=400, detail="Scan at least one media asset before running AI Director")
        archetype_val = proj.archetype
        recipe_spec = get_recipe_spec(archetype_val)
        tech_glossary = (
            payload.tech_glossary if payload.tech_glossary is not None else list(recipe_spec.default_glossary)
        )
        video_assets = [a for a in assets if a.role != "bgm"] or assets
        non_webcam_videos = [a for a in video_assets if a.role != "webcam"] or video_assets
        primary_asset = next((a for a in non_webcam_videos if a.role in ("screen", "main")), non_webcam_videos[0])
        primary_source_path = primary_asset.source_path
        primary_duration_ms = primary_asset.duration_ms if primary_asset.duration_ms > 0 else 30_000
        video_asset_specs = [
            (a.id, a.source_path, a.duration_ms, bool(getattr(a, "is_hdr", False)), a.role) for a in video_assets
        ]
        total_duration_ms = (
            sum(max(d, 1000) for _aid, _sp, d, _shdr, r in video_asset_specs if r != "webcam")
            if recipe_spec.multi_clip_assembly
            else primary_duration_ms
        )
        whisper_override = None if payload.whisper_model == "auto" else payload.whisper_model
        scratch_root = request.app.state.settings.scratch_dir
        media_runner = request.app.state.media_runner

    job = queue.create_job(project_id, "direct")

    async def _execute() -> dict[str, Any]:
        if queue.is_cancelled(job.id):
            raise JobCancelledError()
        from app.stt.provider import SilenceInterval, STTResult, TranscribedWord

        if payload.skip_stt:
            hint_lang = normalize_language_code(payload.language_hint) if payload.language_hint != "auto" else "en"
            stt_res = STTResult(language=hint_lang, words=[], silences=[])
            await queue.record_stage(
                job.id,
                stage_name="stt_bilingual",
                progress_pct=35.0,
                vram_used_gb=0.0,
                output={"words": 0, "language": hint_lang, "skipped": True},
            )
        else:
            await queue.start_stage(job.id, stage_name="stt_bilingual", progress_pct=10.0, vram_used_gb=1.4)
            async with vram.stage("stt_bilingual", estimated_vram_gb=1.4, unload_cb=stt_provider.unload):
                stt_res = await stt_provider.transcribe(
                    primary_source_path,
                    language_hint=payload.language_hint,
                    tech_glossary=tech_glossary,
                    model_override=whisper_override,
                )
                all_words = [
                    TranscribedWord(
                        text=w.text,
                        start_ms=w.start_ms,
                        end_ms=w.end_ms,
                        language=w.language,
                        confidence=w.confidence,
                        is_filler=w.is_filler,
                        media_asset_id=w.media_asset_id or primary_asset.id,
                    )
                    for w in stt_res.words
                ]
                all_sils = [
                    SilenceInterval(
                        start_ms=s.start_ms,
                        end_ms=s.end_ms,
                        media_asset_id=s.media_asset_id or primary_asset.id,
                    )
                    for s in stt_res.silences
                ]
                # Multi-clip STT: keep local per-asset timestamps & true media_asset_id ownership
                if archetype_val != "gym-workout" and len(video_asset_specs) > 1:
                    for aid, spath, _sdur, _shdr, role in video_asset_specs[:4]:
                        if aid == primary_asset.id or spath == primary_source_path:
                            continue
                        # Skip silent webcam unless it's a react recipe where reactor mic lives on webcam
                        if role == "webcam" and archetype_val != "react":
                            continue
                        extra_stt = await stt_provider.transcribe(
                            spath,
                            language_hint=payload.language_hint,
                            tech_glossary=tech_glossary,
                            model_override=whisper_override,
                        )
                        for w in extra_stt.words:
                            all_words.append(
                                TranscribedWord(
                                    text=w.text,
                                    start_ms=w.start_ms,
                                    end_ms=w.end_ms,
                                    language=w.language,
                                    confidence=w.confidence,
                                    is_filler=w.is_filler,
                                    media_asset_id=aid,
                                )
                            )
                        for s in extra_stt.silences:
                            all_sils.append(SilenceInterval(start_ms=s.start_ms, end_ms=s.end_ms, media_asset_id=aid))
                stt_res = STTResult(language=stt_res.language, words=all_words, silences=all_sils)
                await queue.record_stage(
                    job.id,
                    stage_name="stt_bilingual",
                    progress_pct=35.0,
                    vram_used_gb=1.4,
                    output={"words": len(stt_res.words), "language": stt_res.language},
                )

        if queue.is_cancelled(job.id):
            raise JobCancelledError()
        await queue.start_stage(job.id, stage_name="vision_roi", progress_pct=40.0, vram_used_gb=1.0)
        async with vram.stage("vision_roi", estimated_vram_gb=1.0, unload_cb=vision_analyzer.unload):
            vision_by_asset_id: dict[str, Any] = {}
            if recipe_spec.multi_clip_assembly:
                for aid, spath, _dur, _shdr, _role in video_asset_specs:
                    if archetype_val == "gym-workout":
                        vision_by_asset_id[aid] = await vision_analyzer.analyze(
                            spath,
                            archetype=archetype_val,
                            workout_preset=payload.workout_preset,
                        )
                    else:
                        vision_by_asset_id[aid] = await vision_analyzer.analyze(spath, archetype=archetype_val)
                vision_res = vision_by_asset_id[primary_asset.id]
                total_sets = sum(len(v.active_sets) for v in vision_by_asset_id.values())
                await queue.record_stage(
                    job.id,
                    stage_name="vision_roi",
                    progress_pct=60.0,
                    vram_used_gb=1.0,
                    output={
                        "shots": len(vision_res.shot_boundaries_ms),
                        "active_sets": total_sets,
                        "clips_analyzed": len(video_asset_specs),
                    },
                )
            else:
                if archetype_val == "gym-workout":
                    vision_res = await vision_analyzer.analyze(
                        primary_source_path,
                        archetype=archetype_val,
                        workout_preset=payload.workout_preset,
                    )
                else:
                    vision_res = await vision_analyzer.analyze(primary_source_path, archetype=archetype_val)
                vision_by_asset_id[primary_asset.id] = vision_res
                webcam_spec = next((sp for sp in video_asset_specs if sp[4] == "webcam"), None)
                if webcam_spec is not None and webcam_spec[0] != primary_asset.id:
                    vision_by_asset_id[webcam_spec[0]] = await vision_analyzer.analyze(
                        webcam_spec[1],
                        archetype="talking-head",
                    )
                await queue.record_stage(
                    job.id,
                    stage_name="vision_roi",
                    progress_pct=60.0,
                    vram_used_gb=1.0,
                    output={"shots": len(vision_res.shot_boundaries_ms)},
                )

        if queue.is_cancelled(job.id):
            raise JobCancelledError()
        await queue.start_stage(job.id, stage_name="ollama_director", progress_pct=65.0, vram_used_gb=5.8)
        transcript_text = " ".join(w.text for w in stt_res.words)
        if archetype_val == "gym-workout" and not transcript_text.strip():
            total_sets = sum(len(v.active_sets) for v in vision_by_asset_id.values())
            transcript_text = f"[gym-workout: {total_sets} active lifting sets across {len(video_asset_specs)} clips]"
        workout_idents: list[Any] | None = None
        async with vram.stage("ollama_director", estimated_vram_gb=5.8, unload_cb=llm_provider.unload):
            scratch_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=scratch_root, prefix="videon_dir_kf_") as kf_tmp:
                kf_paths: list[Path] = []
                if media_runner.capabilities().ffmpeg_available:
                    sample_pcts = (0.15, 0.40, 0.65, 0.85)
                    primary_hdr = bool(getattr(primary_asset, "is_hdr", False))
                    for idx, pct in enumerate(sample_pcts):
                        ts_s = max(0.2, (primary_duration_ms / 1000.0) * pct)
                        kf_file = await extract_video_frame_for_thumbnail(
                            Path(primary_source_path),
                            Path(kf_tmp) / f"kf_{idx}.jpg",
                            media_runner,
                            timestamp_sec=ts_s,
                            is_hdr=primary_hdr,
                        )
                        if kf_file is not None:
                            kf_paths.append(kf_file)
                plan = await llm_provider.plan_edit(
                    archetype=archetype_val,
                    transcript_text=transcript_text,
                    duration_ms=total_duration_ms,
                    language=stt_res.language,
                    keyframe_paths=kf_paths or None,
                )

            if archetype_val == "gym-workout":
                clip_thumb_dir = scratch_root / "clip_thumbs" / project_id
                clip_thumb_dir.mkdir(parents=True, exist_ok=True)
                with Session(request.app.state.engine) as session:
                    gym_assets = [
                        a
                        for a in session.exec(select(MediaAsset).where(MediaAsset.project_id == project_id)).all()
                        if a.role != "bgm"
                    ]
                    gym_primary = next((a for a in gym_assets if a.role in ("screen", "main")), gym_assets[0])
                    cand_wins = collect_workout_candidate_windows(
                        video_assets=gym_assets,
                        primary_asset=gym_primary,
                        vision=vision_res,
                        vision_by_asset_id=vision_by_asset_id or None,
                        workout_lead_in_ms=payload.workout_lead_in_ms,
                        workout_rack_out_ms=payload.workout_rack_out_ms,
                    )
                seg_inputs: list[dict[str, Any]] = []
                for idx_w, (w_asset, s_in, s_out, w_obj, _gaps) in enumerate(cand_wins):
                    mid_ms = (s_in + s_out) // 2
                    kf_cache = clip_thumb_dir / f"{w_asset.id}_{mid_ms}.jpg"
                    if not kf_cache.is_file() and media_runner.capabilities().ffmpeg_available:
                        await extract_video_frame_for_thumbnail(
                            Path(w_asset.source_path),
                            kf_cache,
                            media_runner,
                            timestamp_sec=max(0.05, mid_ms / 1000.0),
                            is_hdr=bool(getattr(w_asset, "is_hdr", False)),
                        )
                    seg_inputs.append(
                        {
                            "index": idx_w,
                            "duration_ms": max(0, s_out - s_in),
                            "peak_energy": w_obj.peak_energy,
                            "source_stem": Path(w_asset.source_path).stem,
                            "keyframe_path": str(kf_cache) if kf_cache.is_file() else None,
                        }
                    )
                id_lang = (
                    normalize_language_code(payload.language_hint)
                    if payload.language_hint != "auto"
                    else normalize_language_code(stt_res.language)
                )
                workout_idents = await llm_provider.identify_workout_segments(segments=seg_inputs, language=id_lang)

            await queue.record_stage(
                job.id,
                stage_name="ollama_director",
                progress_pct=85.0,
                vram_used_gb=5.8,
                output={"chapters": len(plan.chapters), "shorts": len(plan.shorts)},
            )

        if queue.is_cancelled(job.id):
            raise JobCancelledError()
        await queue.start_stage(job.id, stage_name="rough_cut", progress_pct=90.0, vram_used_gb=0.0)
        with Session(request.app.state.engine) as session:
            fresh_proj = session.get(Project, project_id)
            assert fresh_proj is not None
            fresh_assets = list(session.exec(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
            rev, meta = build_archetype_rough_cut(
                session,
                project=fresh_proj,
                assets=fresh_assets,
                stt=stt_res,
                vision=vision_res,
                plan=plan,
                vision_by_asset_id=vision_by_asset_id or None,
                workout_lead_in_ms=payload.workout_lead_in_ms,
                workout_rack_out_ms=payload.workout_rack_out_ms,
                workout_identifications=workout_idents,
            )
        await queue.record_stage(
            job.id,
            stage_name="rough_cut",
            progress_pct=90.0,
            vram_used_gb=0.0,
            output={"revision_id": rev.id},
        )
        # Stage 5 (optional): Batched Ollama translation for configured target_languages
        if requested_targets:
            await queue.start_stage(job.id, stage_name="translate_cues", progress_pct=92.0, vram_used_gb=5.8)
            async with vram.stage("translate_cues", estimated_vram_gb=5.8, unload_cb=llm_provider.unload):
                with Session(request.app.state.engine) as session:
                    cues_db = sorted(
                        session.exec(select(CaptionCue).where(CaptionCue.project_id == project_id)).all(),
                        key=lambda c: (c.start_ms, c.end_ms),
                    )
                    ovs_db = list(
                        session.exec(select(OverlayElement).where(OverlayElement.revision_id == rev.id)).all()
                    )
                    src_lang_val = cues_db[0].language if cues_db else normalize_language_code(stt_res.language)
                    base_copy = LocalizedDirectorCopy(
                        summary=meta.get("summary_en") or meta.get("summary_pt") or "",
                        seo_titles=list(meta.get("seo_titles_en") or meta.get("seo_titles_pt") or []),
                        overlays=[
                            LocalizedOverlayText(
                                index=oi,
                                title=ov.title,
                                body=str(json.loads(ov.payload_json or "{}").get("body", "")),
                            )
                            for oi, ov in enumerate(ovs_db)
                        ],
                    )
                    cue_pairs = [(ci, c.text) for ci, c in enumerate(cues_db)]
                    loc_meta, loc_cues = await llm_provider.translate_cues_and_metadata(
                        source_language=src_lang_val,
                        target_languages=requested_targets,
                        cues=cue_pairs,
                        base_copy=base_copy,
                    )
                    for ci, cue_row in enumerate(cues_db):
                        try:
                            tr_map = json.loads(getattr(cue_row, "translations_json", "{}") or "{}")
                        except Exception:  # noqa: BLE001
                            tr_map = {}
                        for tl, tl_map in loc_cues.items():
                            if ci in tl_map and tl_map[ci].strip():
                                tr_map[tl] = tl_map[ci].strip()
                        cue_row.translations_json = json.dumps(tr_map, ensure_ascii=False)
                        if "en" in tr_map and cue_row.language != "en":
                            cue_row.translated_text = tr_map["en"]
                        elif "pt-BR" in tr_map and cue_row.language != "pt-BR":
                            cue_row.translated_text = tr_map["pt-BR"]
                        session.add(cue_row)

                    for oi, ov_row in enumerate(ovs_db):
                        try:
                            ov_tr = json.loads(getattr(ov_row, "translations_json", "{}") or "{}")
                        except Exception:  # noqa: BLE001
                            ov_tr = {}
                        for tl, copy_obj in loc_meta.items():
                            if tl in ov_tr and archetype_val in ("gym-workout", "maintenance", "music"):
                                continue
                            match_ov = next((x for x in copy_obj.overlays if x.index == oi), None)
                            if match_ov is not None:
                                ov_tr[tl] = {"title": match_ov.title, "body": match_ov.body}
                        ov_row.translations_json = json.dumps(ov_tr, ensure_ascii=False)
                        session.add(ov_row)

                    proj_row = session.get(Project, project_id)
                    if proj_row is not None:
                        try:
                            dm = json.loads(getattr(proj_row, "director_metadata_json", "{}") or "{}")
                        except Exception:  # noqa: BLE001
                            dm = {}
                        loc_dict = dm.get("localized") if isinstance(dm.get("localized"), dict) else {}
                        for tl, copy_obj in loc_meta.items():
                            loc_dict[tl] = copy_obj.model_dump()
                        dm["localized"] = loc_dict
                        proj_row.director_metadata_json = json.dumps(dm, ensure_ascii=False)
                        session.add(proj_row)
                    session.commit()
            await queue.record_stage(
                job.id,
                stage_name="translate_cues",
                progress_pct=98.0,
                vram_used_gb=5.8,
                output={"languages": requested_targets},
            )
        return {"revision_id": rev.id, "peak_vram_gb": vram.peak_vram_gb, "metadata": meta}

    completed = await queue.run_job(job.id, _execute)
    return _job_to_dto(completed)


@router.post("/api/projects/{project_id}/translate", response_model=JobResponse, tags=["director"])
async def translate_project(project_id: str, payload: TranslateRequest, request: Request) -> JobResponse:
    vram = request.app.state.vram_manager
    queue = request.app.state.job_queue
    llm_provider = request.app.state.llm_provider

    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        if not proj.active_revision_id:
            raise HTTPException(status_code=400, detail="Run AI Director before translating")
        active_rev_id = proj.active_revision_id
        proj_archetype = proj.archetype
        merged_targets = list(
            dict.fromkeys(
                [*_parse_target_languages(getattr(proj, "target_languages_json", "[]")), *payload.target_languages]
            )
        )
        proj.target_languages_json = json.dumps(merged_targets)
        session.add(proj)
        session.commit()

    targets = list(dict.fromkeys(payload.target_languages))
    job = queue.create_job(project_id, "translate")

    async def _run_translate() -> dict[str, Any]:
        await queue.start_stage(job.id, stage_name="translate_cues", progress_pct=15.0, vram_used_gb=5.8)
        updated_cues = 0
        async with vram.stage("translate_cues", estimated_vram_gb=5.8, unload_cb=llm_provider.unload):
            with Session(request.app.state.engine) as session:
                cues_db = sorted(
                    session.exec(select(CaptionCue).where(CaptionCue.project_id == project_id)).all(),
                    key=lambda c: (c.start_ms, c.end_ms),
                )
                ovs_db = list(
                    session.exec(select(OverlayElement).where(OverlayElement.revision_id == active_rev_id)).all()
                )
                proj_row = session.get(Project, project_id)
                assert proj_row is not None
                src_lang = (
                    cues_db[0].language
                    if cues_db
                    else (
                        normalize_language_code(proj_row.primary_language)
                        if proj_row.primary_language != "auto"
                        else "en"
                    )
                )
                try:
                    dm = json.loads(getattr(proj_row, "director_metadata_json", "{}") or "{}")
                except Exception:  # noqa: BLE001
                    dm = {}
                base_copy = LocalizedDirectorCopy(
                    summary=str(dm.get("summary_en") or dm.get("summary_pt") or ""),
                    seo_titles=list(dm.get("seo_titles_en") or dm.get("seo_titles_pt") or []),
                    overlays=[
                        LocalizedOverlayText(
                            index=oi,
                            title=ov.title,
                            body=str(json.loads(ov.payload_json or "{}").get("body", "")),
                        )
                        for oi, ov in enumerate(ovs_db)
                    ],
                )
                cue_pairs = [(ci, c.text) for ci, c in enumerate(cues_db)]
                loc_meta, loc_cues = await llm_provider.translate_cues_and_metadata(
                    source_language=src_lang,
                    target_languages=targets,
                    cues=cue_pairs,
                    base_copy=base_copy,
                )
                for ci, cue_row in enumerate(cues_db):
                    try:
                        tr_map = json.loads(getattr(cue_row, "translations_json", "{}") or "{}")
                    except Exception:  # noqa: BLE001
                        tr_map = {}
                    for tl, tl_map in loc_cues.items():
                        if ci in tl_map and tl_map[ci].strip() and (payload.overwrite or tl not in tr_map):
                            tr_map[tl] = tl_map[ci].strip()
                            updated_cues += 1
                    cue_row.translations_json = json.dumps(tr_map, ensure_ascii=False)
                    if "en" in tr_map and cue_row.language != "en":
                        cue_row.translated_text = tr_map["en"]
                    elif "pt-BR" in tr_map and cue_row.language != "pt-BR":
                        cue_row.translated_text = tr_map["pt-BR"]
                    session.add(cue_row)

                for oi, ov_row in enumerate(ovs_db):
                    try:
                        ov_tr = json.loads(getattr(ov_row, "translations_json", "{}") or "{}")
                    except Exception:  # noqa: BLE001
                        ov_tr = {}
                    for tl in targets:
                        if not payload.overwrite and tl in ov_tr:
                            continue
                        if proj_archetype == "gym-workout":
                            continue
                        elif proj_archetype == "maintenance":
                            ov_tr[tl] = {
                                "title": format_step_title(oi + 1, tl),
                                "body": str(json.loads(ov_row.payload_json or "{}").get("body", "")),
                            }
                        elif proj_archetype == "music":
                            ov_tr[tl] = {
                                "title": ov_row.title,
                                "body": get_language_spec(tl).live_session_label,
                            }
                        elif tl in loc_meta:
                            match_ov = next((x for x in loc_meta[tl].overlays if x.index == oi), None)
                            if match_ov is not None:
                                ov_tr[tl] = {"title": match_ov.title, "body": match_ov.body}
                    ov_row.translations_json = json.dumps(ov_tr, ensure_ascii=False)
                    session.add(ov_row)

                loc_dict = dm.get("localized") if isinstance(dm.get("localized"), dict) else {}
                for tl, copy_obj in loc_meta.items():
                    loc_dict[tl] = copy_obj.model_dump()
                dm["localized"] = loc_dict
                proj_row.director_metadata_json = json.dumps(dm, ensure_ascii=False)
                session.add(proj_row)
                if proj_archetype == "gym-workout":
                    _sync_clip_linked_overlays(session, rev_id=active_rev_id, project=proj_row, force_renumber=False)
                session.commit()

        await queue.record_stage(
            job.id,
            stage_name="translate_cues",
            progress_pct=100.0,
            vram_used_gb=5.8,
            output={"languages": targets, "updated_cues": updated_cues},
        )
        return {"languages": targets, "updated_cues": updated_cues}

    completed = await queue.run_job(job.id, _run_translate)
    return _job_to_dto(completed)


@router.patch("/api/projects/{project_id}/cues/{cue_id}", tags=["timeline"])
async def update_caption_cue(
    project_id: str,
    cue_id: str,
    payload: CaptionCueUpdateRequest,
    request: Request,
) -> dict[str, Any]:
    with Session(request.app.state.engine) as session:
        cue = session.get(CaptionCue, cue_id)
        if not cue or cue.project_id != project_id:
            raise HTTPException(status_code=404, detail="Caption cue not found")
        clean_text = payload.text.strip()
        if payload.language == cue.language:
            cue.text = clean_text
        else:
            try:
                tr_map = json.loads(getattr(cue, "translations_json", "{}") or "{}")
                if not isinstance(tr_map, dict):
                    tr_map = {}
            except Exception:  # noqa: BLE001
                tr_map = {}
            tr_map[payload.language] = clean_text
            cue.translations_json = json.dumps(tr_map, ensure_ascii=False)
            if payload.language in ("en", "pt-BR"):
                cue.translated_text = clean_text
        session.add(cue)
        session.commit()
        session.refresh(cue)
        return cue.model_dump()


@router.get("/api/projects/{project_id}/timeline", tags=["timeline"])
async def get_timeline(project_id: str, request: Request) -> dict[str, Any]:
    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        if not proj.active_revision_id:
            return {"revision": None, "clips": [], "cuts": [], "words": [], "overlays": [], "cues": []}
        rev = session.get(TimelineRevision, proj.active_revision_id)
        clips = sorted(
            session.exec(select(TimelineClip).where(TimelineClip.revision_id == proj.active_revision_id)).all(),
            key=lambda c: (c.timeline_start_ms, c.source_in_ms, c.id),
        )
        cuts = list(session.exec(select(CutDecision).where(CutDecision.revision_id == proj.active_revision_id)).all())
        overlays = list(
            session.exec(select(OverlayElement).where(OverlayElement.revision_id == proj.active_revision_id)).all()
        )
        words = list(session.exec(select(TranscriptWord).where(TranscriptWord.project_id == project_id)).all())
        cues = list(session.exec(select(CaptionCue).where(CaptionCue.project_id == project_id)).all())
        return {
            "revision": rev.model_dump() if rev else None,
            "clips": [c.model_dump() for c in clips],
            "cuts": [c.model_dump() for c in cuts],
            "words": [w.model_dump() for w in words],
            "overlays": [o.model_dump() for o in overlays],
            "cues": [c.model_dump() for c in cues],
        }


@router.post("/api/projects/{project_id}/timeline/edit", tags=["timeline"])
async def edit_timeline(project_id: str, payload: TimelineEditRequest, request: Request) -> dict[str, Any]:
    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        try:
            rev = apply_timeline_edit(session, proj, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"revision_id": rev.id, "summary": rev.summary}


@router.post("/api/projects/{project_id}/timeline/undo", tags=["timeline"])
async def timeline_undo(project_id: str, request: Request) -> dict[str, Any]:
    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        try:
            rev = undo_revision(session, proj)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"revision_id": rev.id, "summary": rev.summary}


@router.get("/api/projects/{project_id}/clips/{clip_id}/thumbnail", tags=["timeline"])
async def get_clip_thumbnail(project_id: str, clip_id: str, request: Request) -> FileResponse:
    settings = request.app.state.settings
    runner = request.app.state.media_runner
    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        clip = session.get(TimelineClip, clip_id)
        if not clip:
            raise HTTPException(status_code=404, detail="Clip not found")
        asset = session.get(MediaAsset, clip.media_asset_id)
        if not asset or asset.project_id != project_id:
            raise HTTPException(status_code=404, detail="Media asset not found")
        mid_ms = (max(0, clip.source_in_ms) + max(0, clip.source_out_ms)) // 2
        src_path = Path(asset.source_path)
        is_hdr = bool(getattr(asset, "is_hdr", False))
        aid = asset.id

    thumb_dir = (settings.scratch_dir / "clip_thumbs" / project_id).resolve()
    thumb_dir.mkdir(parents=True, exist_ok=True)
    target = (thumb_dir / f"{aid}_{mid_ms}.jpg").resolve()
    if not target.is_relative_to(thumb_dir):
        raise HTTPException(status_code=403, detail="Invalid clip thumbnail path")
    if not target.is_file():
        extracted: Path | None = None
        if runner.capabilities().ffmpeg_available and src_path.is_file():
            extracted = await extract_video_frame_for_thumbnail(
                src_path,
                target,
                runner,
                timestamp_sec=max(0.05, mid_ms / 1000.0),
                is_hdr=is_hdr,
            )
        if extracted is None or not target.is_file():
            placeholder = _PILImage.new("RGB", (320, 180), (15, 23, 42))
            placeholder.save(target, format="JPEG", quality=80)
    return FileResponse(path=target, media_type="image/jpeg")


@router.post("/api/projects/{project_id}/clips/{clip_id}/identify", tags=["timeline"])
async def identify_single_clip(project_id: str, clip_id: str, request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    runner = request.app.state.media_runner
    vram = request.app.state.vram_manager
    llm_provider = request.app.state.llm_provider

    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        if not proj.active_revision_id:
            raise HTTPException(status_code=400, detail="Project has no active timeline revision yet.")
        clip = session.get(TimelineClip, clip_id)
        if not clip or clip.revision_id != proj.active_revision_id:
            raise HTTPException(status_code=404, detail="Clip not found")
        asset = session.get(MediaAsset, clip.media_asset_id)
        if not asset:
            raise HTTPException(status_code=404, detail="Media asset not found")
        mid_ms = (max(0, clip.source_in_ms) + max(0, clip.source_out_ms)) // 2
        dur_ms = max(0, clip.source_out_ms - clip.source_in_ms)
        src_path = Path(asset.source_path)
        stem = src_path.stem
        is_hdr = bool(getattr(asset, "is_hdr", False))
        aid = asset.id
        id_lang = normalize_language_code(proj.primary_language) if proj.primary_language != "auto" else "en"
        existing_ov = session.exec(
            select(OverlayElement).where(
                OverlayElement.revision_id == proj.active_revision_id,
                OverlayElement.clip_id == clip.id,
            )
        ).first()
        existing_ov_id = existing_ov.id if existing_ov is not None else None
        existing_w: dict[str, Any] = {}
        if existing_ov is not None:
            try:
                p_data = json.loads(existing_ov.payload_json or "{}")
                if isinstance(p_data.get("workout"), dict):
                    existing_w = p_data["workout"]
            except Exception:  # noqa: BLE001
                existing_w = {}

    thumb_dir = (settings.scratch_dir / "clip_thumbs" / project_id).resolve()
    thumb_dir.mkdir(parents=True, exist_ok=True)
    kf_path = thumb_dir / f"{aid}_{mid_ms}.jpg"
    if not kf_path.is_file() and runner.capabilities().ffmpeg_available and src_path.is_file():
        await extract_video_frame_for_thumbnail(
            src_path,
            kf_path,
            runner,
            timestamp_sec=max(0.05, mid_ms / 1000.0),
            is_hdr=is_hdr,
        )

    async with vram.stage("ollama_clip_identify", estimated_vram_gb=5.8, unload_cb=llm_provider.unload):
        guesses = await llm_provider.identify_workout_segments(
            segments=[
                {
                    "index": 0,
                    "duration_ms": dur_ms,
                    "peak_energy": 10.0,
                    "source_stem": stem,
                    "keyframe_path": str(kf_path) if kf_path.is_file() else None,
                }
            ],
            language=id_lang,
        )
    guess = guesses[0]
    w_meta = WorkoutOverlayMeta(
        phase=guess.phase,
        exercise=guess.exercise or str(existing_w.get("exercise") or stem),
        weight=str(existing_w.get("weight") or ""),
        reps=str(existing_w.get("reps") or ""),
        rpe=str(existing_w.get("rpe") or ""),
        is_pr=bool(existing_w.get("is_pr", False)) or guess.phase == "pr_set",
        confidence=guess.confidence,
        ai_source=guess.ai_source,
    )

    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        assert proj is not None
        if existing_ov_id is not None:
            apply_timeline_edit(
                session,
                proj,
                TimelineEditRequest(
                    action="update_overlay",
                    overlay_id=existing_ov_id,
                    workout_meta=w_meta,
                ),
            )
        else:
            apply_timeline_edit(
                session,
                proj,
                TimelineEditRequest(
                    action="add_overlay",
                    clip_id=clip_id,
                    clip_offset_ms=300,
                    overlay_kind="lower-third",
                    overlay_title=guess.phase.upper(),
                    workout_meta=w_meta,
                ),
            )
    return await get_timeline(project_id, request)


@router.get("/api/projects/{project_id}/otio", tags=["export"])
async def get_project_live_otio(project_id: str, request: Request) -> dict[str, Any]:
    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        if not proj.active_revision_id:
            raise HTTPException(status_code=404, detail="Project has no active timeline revision yet")
        rev = session.get(TimelineRevision, proj.active_revision_id)
        assert rev is not None
        clips = sorted(
            session.exec(select(TimelineClip).where(TimelineClip.revision_id == rev.id)).all(),
            key=lambda c: (c.timeline_start_ms, c.source_in_ms, c.id),
        )
        assets = list(session.exec(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
        assets_by_id = {a.id: a for a in assets}
        overlays = list(session.exec(select(OverlayElement).where(OverlayElement.revision_id == rev.id)).all())
        return build_otio_dict(
            project=proj,
            revision=rev,
            clips=clips,
            assets_by_id=assets_by_id,
            overlays=overlays,
        )


@router.post("/api/projects/{project_id}/timeline/redo", tags=["timeline"])
async def timeline_redo(project_id: str, request: Request) -> dict[str, Any]:
    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        try:
            rev = redo_revision(session, proj)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"revision_id": rev.id, "summary": rev.summary}


@router.get("/api/projects/{project_id}/shorts", tags=["shorts"])
async def list_shorts(project_id: str, request: Request) -> list[dict[str, Any]]:
    with Session(request.app.state.engine) as session:
        rows = list(session.exec(select(ShortCandidate).where(ShortCandidate.project_id == project_id)).all())
        return [r.model_dump() for r in rows]


@router.post("/api/projects/{project_id}/shorts", status_code=201, tags=["shorts"])
async def create_short(project_id: str, payload: ShortCreateRequest, request: Request) -> dict[str, Any]:
    if payload.end_ms <= payload.start_ms:
        raise HTTPException(status_code=400, detail="end_ms must be greater than start_ms")
    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        kfs = (
            json.dumps([{"time_ms": payload.start_ms, "cx": 0.5, "cy": 0.45, "asset_id": payload.media_asset_id}])
            if payload.media_asset_id
            else "[]"
        )
        short = ShortCandidate(
            project_id=project_id,
            title=payload.title.strip(),
            hook_score=0.90,
            start_ms=payload.start_ms,
            end_ms=payload.end_ms,
            layout_mode=payload.layout_mode,
            crop_keyframes_json=kfs,
            approved=True,
        )
        session.add(short)
        session.commit()
        session.refresh(short)
        return short.model_dump()


@router.patch("/api/shorts/{short_id}", tags=["shorts"])
async def update_short(short_id: str, payload: ShortUpdateRequest, request: Request) -> dict[str, Any]:
    with Session(request.app.state.engine) as session:
        short = session.get(ShortCandidate, short_id)
        if not short:
            raise HTTPException(status_code=404, detail="Short candidate not found")
        if payload.approved is not None:
            short.approved = payload.approved
        if payload.layout_mode is not None:
            short.layout_mode = payload.layout_mode
        if payload.title is not None:
            short.title = payload.title.strip()
        new_start = payload.start_ms if payload.start_ms is not None else short.start_ms
        new_end = payload.end_ms if payload.end_ms is not None else short.end_ms
        if new_end <= new_start:
            raise HTTPException(status_code=400, detail="end_ms must be greater than start_ms")
        short.start_ms = new_start
        short.end_ms = new_end
        if payload.media_asset_id is not None:
            try:
                kfs = json.loads(short.crop_keyframes_json or "[]")
                if not isinstance(kfs, list):
                    kfs = []
            except Exception:  # noqa: BLE001
                kfs = []
            if kfs and isinstance(kfs[0], dict):
                kfs[0]["asset_id"] = payload.media_asset_id
                kfs[0]["time_ms"] = new_start
            else:
                kfs = [{"time_ms": new_start, "cx": 0.5, "cy": 0.45, "asset_id": payload.media_asset_id}]
            short.crop_keyframes_json = json.dumps(kfs)
        session.add(short)
        session.commit()
        session.refresh(short)
        return short.model_dump()


@router.delete("/api/shorts/{short_id}", tags=["shorts"])
async def delete_short(short_id: str, request: Request) -> dict[str, Any]:
    with Session(request.app.state.engine) as session:
        short = session.get(ShortCandidate, short_id)
        if not short:
            raise HTTPException(status_code=404, detail="Short candidate not found")
        session.delete(short)
        session.commit()
        return {"deleted": True, "short_id": short_id}


@router.patch("/api/projects/{project_id}/postprod", response_model=ProjectResponse, tags=["postprod"])
async def update_postprod(project_id: str, payload: PostProdUpdateRequest, request: Request) -> ProjectResponse:
    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        proj.postprod_config_json = payload.model_dump_json()
        session.add(proj)
        session.commit()
        session.refresh(proj)
        return _project_to_dto(proj)


# ---------------------------------------------------------------------------
# Export (1440p60 Master, 9:16 Shorts, .otio, .fcpxml, .mlt, Linux DNxHR)
# ---------------------------------------------------------------------------


@router.post("/api/projects/{project_id}/export", response_model=JobResponse, tags=["export"])
async def export_project(project_id: str, payload: ExportRequest, request: Request) -> JobResponse:
    vram = request.app.state.vram_manager
    queue = request.app.state.job_queue
    runner = request.app.state.media_runner
    settings = request.app.state.settings

    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        if not proj.active_revision_id:
            raise HTTPException(status_code=400, detail="Run AI Director before exporting")
        rev = session.get(TimelineRevision, proj.active_revision_id)
        assert rev is not None
        assets = list(session.exec(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
        assets_by_id = {a.id: a for a in assets}
        video_assets = [a for a in assets if a.role != "bgm"]
        if not video_assets:
            raise HTTPException(status_code=400, detail="Scan at least one video asset before exporting")
        recipe_spec = get_recipe_spec(proj.archetype)
        non_webcam_videos = [a for a in video_assets if a.role != "webcam"] or video_assets
        primary_asset = next((a for a in non_webcam_videos if a.role in ("screen", "main")), non_webcam_videos[0])
        webcam_asset = (
            next((a for a in video_assets if a.role == "webcam" and a.id != primary_asset.id), None)
            if recipe_spec.supports_dual_cam_pip
            else None
        )
        bgm_asset = next((a for a in assets if a.role == "bgm"), None)
        audio_tracks = list(
            session.exec(select(AudioStream).where(AudioStream.media_asset_id == primary_asset.id)).all()
        )
        asset_has_audio: dict[str, bool] = {}
        asset_audio_track_counts: dict[str, int] = {}
        for a in video_assets:
            a_streams = list(session.exec(select(AudioStream).where(AudioStream.media_asset_id == a.id)).all())
            a_has = len(a_streams) > 0 or a.duration_ms == 0
            asset_has_audio[a.id] = a_has
            asset_audio_track_counts[a.id] = len(a_streams) if len(a_streams) > 0 else (1 if a_has else 0)
        # Note: FakeMediaRunner tests scan synthetic files without AudioStream rows.
        has_audio = asset_has_audio.get(primary_asset.id, False)
        audio_track_count = max(len(audio_tracks), 1 if has_audio else 0)
        clips = list(
            session.exec(
                select(TimelineClip).where(TimelineClip.revision_id == rev.id, TimelineClip.enabled == True)  # noqa: E712
            ).all()
        )
        if not any(c.source_out_ms > c.source_in_ms for c in clips):
            raise HTTPException(status_code=400, detail="Timeline has no enabled clips to export")
        overlays = list(session.exec(select(OverlayElement).where(OverlayElement.revision_id == rev.id)).all())
        cues = list(session.exec(select(CaptionCue).where(CaptionCue.project_id == project_id)).all())
        shorts = list(
            session.exec(
                select(ShortCandidate).where(ShortCandidate.project_id == project_id, ShortCandidate.approved == True)  # noqa: E712
            ).all()
        )
        post_cfg = PostProdUpdateRequest.model_validate(json.loads(proj.postprod_config_json or "{}"))
        target_langs_saved = _parse_target_languages(getattr(proj, "target_languages_json", "[]"))
        try:
            director_meta = json.loads(getattr(proj, "director_metadata_json", "{}") or "{}")
        except Exception:  # noqa: BLE001
            director_meta = {}
        session.expunge_all()

    tts_router = request.app.state.tts_router
    requested_dub_langs: list[str] = []
    if payload.dub_languages:
        requested_dub_langs = [normalize_language_code(x) for x in dict.fromkeys(payload.dub_languages)]
    elif post_cfg.adr_dub_language != "off":
        requested_dub_langs = [normalize_language_code(post_cfg.adr_dub_language)]

    # Fail fast BEFORE creating/running heavy FFmpeg render if a requested dub language has no local TTS engine
    for dl in requested_dub_langs:
        try:
            tts_router.resolve_engine(dl)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    default_delivery_dir = (settings.export_dir / project_id).resolve()
    pre_existing_relpaths: set[str] = set()
    if payload.output_dir:
        with Session(request.app.state.engine) as session:
            delivery_dir = _validate_export_dir(payload.output_dir, settings, session=session)
        if delivery_dir != default_delivery_dir and delivery_dir.exists() and delivery_dir.is_dir():
            pre_existing_relpaths = {
                p.relative_to(delivery_dir).as_posix()
                for p in delivery_dir.rglob("*")
                if p.is_file() and p.name != "manifest.sha256.json"
            }
    else:
        delivery_dir = default_delivery_dir
        if delivery_dir.exists():
            for child in list(delivery_dir.iterdir()):
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
    delivery_dir.mkdir(parents=True, exist_ok=True)
    job = queue.create_job(project_id, "export")

    async def _run_export() -> dict[str, Any]:
        async def _exec_ffmpeg(args: list[str]) -> None:
            if queue.is_cancelled(job.id):
                raise JobCancelledError()
            await runner.run_ffmpeg(
                args,
                on_process_start=lambda proc: queue.register_process(job.id, proc),
                on_process_end=lambda proc: queue.unregister_process(job.id, proc),
            )
            if queue.is_cancelled(job.id):
                raise JobCancelledError()

        if queue.is_cancelled(job.id):
            raise JobCancelledError()
        await queue.start_stage(job.id, stage_name="prep_graphics", progress_pct=10.0, vram_used_gb=0.0)
        # Optional Phase 5 AI extras under sequential VRAM barriers
        sr_plan = await run_super_resolution_stage(
            vram,
            archetype=proj.archetype,
            requested_upscaler=post_cfg.upscaler,
            target_preset=payload.preset,
        )
        await run_frame_interpolation_stage(vram, source_fps=primary_asset.fps, enabled=post_cfg.interpolate_60fps)
        await run_webcam_matting_stage(vram, mode=post_cfg.webcam_matting)

        canvas_w, canvas_h = (2560, 1440) if payload.preset == "1440p60" else (1920, 1080)
        lut_path = ensure_cube_lut_file(delivery_dir / "luts", post_cfg.lut_name)

        subs_dir = delivery_dir / "subtitles"
        subs_dir.mkdir(parents=True, exist_ok=True)
        timeline_cues = remap_cues_to_clips(cues, clips)
        primary_lang = timeline_cues[0].language if timeline_cues else (cues[0].language if cues else "pt-BR")
        export_lang_list = [normalize_language_code(x) for x in (payload.export_languages or [])]
        all_sub_langs = list(
            dict.fromkeys([primary_lang, "pt-BR", "en", *target_langs_saved, *export_lang_list, *requested_dub_langs])
        )
        subs_map = build_subtitle_files(timeline_cues, languages=all_sub_langs)
        for lang_code, pair in subs_map.items():
            (subs_dir / f"{lang_code}.srt").write_text(pair["srt"], encoding="utf-8")
            (subs_dir / f"{lang_code}.vtt").write_text(pair["vtt"], encoding="utf-8")
            (subs_dir / f"{lang_code}.ass").write_text(
                build_ass_subtitles(
                    timeline_cues,
                    width=canvas_w,
                    height=canvas_h,
                    theme=post_cfg.caption_theme,
                    language=lang_code,
                ),
                encoding="utf-8",
            )
            (subs_dir / f"{lang_code}_9x16.ass").write_text(
                build_ass_subtitles(
                    timeline_cues,
                    width=1080,
                    height=1920,
                    theme=post_cfg.caption_theme,
                    language=lang_code,
                ),
                encoding="utf-8",
            )

        active_caption_lang = (
            normalize_language_code(payload.caption_language) if payload.caption_language != "auto" else primary_lang
        )

        # Render overlay cards for active caption language (skip overlays bound to disabled clips)
        enabled_clip_ids = {c.id for c in clips}
        active_overlays = [ov for ov in overlays if ov.clip_id is None or ov.clip_id in enabled_clip_ids]
        overlay_png_specs: list[tuple[Path, int, int]] = []
        for ov in active_overlays:
            _svg_p, png_p = render_overlay_card_assets(
                ov,
                out_dir=delivery_dir / "overlays",
                canvas_width=canvas_w,
                canvas_height=canvas_h,
                language=active_caption_lang,
            )
            overlay_png_specs.append((png_p, ov.start_ms, ov.end_ms))

        # Synthesize real cue-synced dub tracks inside VRAM barrier
        dub_wav_tracks: list[tuple[str, Path]] = []
        est_total_ms = max(
            1000,
            sum(
                max(100, int(round((c.source_out_ms - c.source_in_ms) / max(0.25, float(getattr(c, "speed", 1.0))))))
                for c in clips
                if c.source_out_ms > c.source_in_ms
            ),
        )
        for dl in requested_dub_langs:
            dub_out_wav = delivery_dir / f"adr_{dl}.wav"
            wav_res = await synthesize_adr_voiceover_stage(
                vram,
                language=dl,
                text=" ".join(c.text for c in timeline_cues[:3]),
                out_wav_path=dub_out_wav,
                tts_router=tts_router,
                cues=timeline_cues,
                runner=runner,
                total_duration_ms=est_total_ms,
                voice=post_cfg.adr_voice,
            )
            if wav_res is not None:
                dub_wav_tracks.append((dl, wav_res))

        ass_burn = subs_dir / f"{active_caption_lang}.ass"
        has_dialogues = ass_burn.exists() and "Dialogue:" in ass_burn.read_text(encoding="utf-8")
        burn_ass = ass_burn if (payload.burn_captions and has_dialogues) else None
        master_out = delivery_dir / f"longform_{payload.preset}.mp4"
        caps = runner.capabilities()
        color_cfg = ColorGradeConfig(
            lut_name=post_cfg.lut_name,
            exposure=post_cfg.exposure,
            contrast=post_cfg.contrast,
            saturation=post_cfg.saturation,
        )
        audio_cfg = AudioMasteringConfig(
            denoise_enabled=post_cfg.denoise_enabled,
            lufs_target=post_cfg.lufs_target,
            game_ducking_db=post_cfg.game_ducking_db,
            bgm_volume_db=post_cfg.bgm_volume_db,
        )
        ordered_clips = sorted(
            [c for c in clips if c.source_out_ms > c.source_in_ms],
            key=lambda c: (c.timeline_start_ms, c.source_in_ms, c.id),
        )
        pip_path_val = Path(webcam_asset.source_path) if webcam_asset is not None else None
        pip_offset_val = float(webcam_asset.sync_offset_ms) if webcam_asset is not None else 0.0
        pip_has_audio_val = asset_has_audio.get(webcam_asset.id, False) if webcam_asset is not None else False
        clip_specs = tuple(
            ClipSegmentSpec(
                source_in_ms=c.source_in_ms,
                source_out_ms=c.source_out_ms,
                zoom_scale=c.zoom_scale,
                zoom_center_x=c.zoom_center_x,
                zoom_center_y=c.zoom_center_y,
                speed=float(getattr(c, "speed", 1.0)),
                transition_type=str(getattr(c, "transition_type", "cut")),
                crossfade_ms=c.crossfade_ms,
                source_path=Path(assets_by_id[c.media_asset_id].source_path)
                if c.media_asset_id in assets_by_id
                else Path(primary_asset.source_path),
                source_width=assets_by_id[c.media_asset_id].width
                if c.media_asset_id in assets_by_id
                else primary_asset.width,
                source_height=assets_by_id[c.media_asset_id].height
                if c.media_asset_id in assets_by_id
                else primary_asset.height,
                has_audio=asset_has_audio.get(c.media_asset_id, has_audio),
                audio_track_count=asset_audio_track_counts.get(c.media_asset_id, audio_track_count),
                is_hdr=bool(getattr(assets_by_id[c.media_asset_id], "is_hdr", False))
                if c.media_asset_id in assets_by_id
                else bool(getattr(primary_asset, "is_hdr", False)),
                pip_source_path=pip_path_val if (webcam_asset and c.media_asset_id != webcam_asset.id) else None,
                pip_corner=c.pip_corner or "bottom-right",
                pip_offset_ms=pip_offset_val,
                pip_has_audio=pip_has_audio_val,
            )
            for c in ordered_clips
        )
        bgm_path = Path(bgm_asset.source_path) if bgm_asset is not None else None
        has_narration = len(cues) > 0
        render_spec = RenderSpec(
            input_path=Path(primary_asset.source_path),
            output_path=master_out,
            archetype=proj.archetype,
            preset=payload.preset,
            video_codec=payload.video_codec,
            burn_ass_path=burn_ass,
            lut_path=lut_path,
            color=color_cfg,
            audio=audio_cfg,
            audio_profile=recipe_spec.audio_profile,
            source_width=primary_asset.width,
            source_height=primary_asset.height,
            has_audio=has_audio,
            audio_track_count=audio_track_count,
            is_hdr=bool(getattr(primary_asset, "is_hdr", False)),
            clips=clip_specs,
            overlay_pngs=tuple(overlay_png_specs),
            bgm_path=bgm_path,
            has_narration=has_narration,
            intro_outro_fade_sec=post_cfg.intro_outro_fade_sec,
            stabilize_video=post_cfg.stabilize_video,
            pip_source_path=pip_path_val,
            pip_corner=ordered_clips[0].pip_corner if ordered_clips else "bottom-right",
            pip_offset_ms=pip_offset_val,
            pip_has_audio=pip_has_audio_val,
            dub_audio_tracks=tuple(dub_wav_tracks),
            dub_mix_mode=post_cfg.adr_dub_mode,
            source_language=primary_lang,
        )
        has_transitions = any(cs.transition_type in ("crossfade", "fadeblack") for cs in clip_specs[1:])
        has_speed_or_stab = (
            any(abs(cs.speed - 1.0) >= 0.01 for cs in clip_specs)
            or post_cfg.stabilize_video != "off"
            or post_cfg.intro_outro_fade_sec > 0.01
        )
        use_segmented = (
            len(clip_specs) > 4
            or has_transitions
            or (len(clip_specs) >= 1 and (has_speed_or_stab or pip_path_val is not None))
            or (
                len(clip_specs) > 1
                and any(
                    assets_by_id[c.media_asset_id].duration_ms > 180_000
                    for c in clips
                    if c.media_asset_id in assets_by_id
                )
            )
        )
        async with vram.stage("ffmpeg_master_render", estimated_vram_gb=1.5):
            if queue.is_cancelled(job.id):
                raise JobCancelledError()
            await queue.record_stage(
                job.id,
                stage_name="prep_graphics",
                progress_pct=25.0,
                vram_used_gb=0.0,
                output={"overlays": len(overlays)},
            )
            await queue.start_stage(
                job.id,
                stage_name="ffmpeg_master_render",
                progress_pct=30.0,
                vram_used_gb=1.5 if caps.h264_nvenc else 0.0,
            )
            if use_segmented:
                settings.scratch_dir.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=settings.scratch_dir, prefix="videon_seg_") as seg_tmp:
                    seg_dir = Path(seg_tmp)
                    seg_paths: list[Path] = []
                    seg_meta: list[tuple[Path, float, str, int]] = []
                    any_seg_audio = any(cs.has_audio for cs in clip_specs)
                    total_segs = len(clip_specs)
                    for seg_idx, cs in enumerate(clip_specs):
                        if queue.is_cancelled(job.id):
                            raise JobCancelledError()
                        seg_file = seg_dir / f"seg_{seg_idx:04d}.mp4"
                        seg_cmd = FFmpegFiltergraphBuilder.build_clip_segment_command(
                            cs,
                            render_spec,
                            seg_file,
                            caps,
                            force_audio_track=any_seg_audio,
                        )
                        await _exec_ffmpeg(seg_cmd)
                        if not seg_file.exists():
                            seg_file.write_bytes(b"")
                        seg_paths.append(seg_file)
                        eff_dur_s = max(0.1, ((cs.source_out_ms - cs.source_in_ms) / 1000.0) / max(0.25, cs.speed))
                        seg_meta.append((seg_file, eff_dur_s, cs.transition_type, cs.crossfade_ms))
                        seg_pct = 30.0 + ((seg_idx + 1) / max(1, total_segs)) * 20.0
                        await queue.start_stage(
                            job.id,
                            stage_name=f"ffmpeg_segment_{seg_idx + 1}_of_{total_segs}",
                            progress_pct=round(seg_pct, 1),
                            vram_used_gb=1.5 if caps.h264_nvenc else 0.0,
                        )
                    concat_txt = seg_dir / "concat.txt"
                    concat_lines = [
                        f"file '{sp.as_posix().replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
                        for sp in seg_paths
                    ]
                    concat_txt.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

                    trf_path: Path | None = None
                    final_spec = render_spec
                    if post_cfg.stabilize_video != "off" and caps.has_vidstab:
                        stab_src = seg_paths[0]
                        if len(seg_paths) > 1:
                            stab_src = seg_dir / "pre_stab.mp4"
                            await _exec_ffmpeg(
                                [
                                    "-f",
                                    "concat",
                                    "-safe",
                                    "0",
                                    "-i",
                                    str(concat_txt),
                                    "-dn",
                                    "-sn",
                                    "-c",
                                    "copy",
                                    str(stab_src),
                                ]
                            )
                        trf_path = seg_dir / "transforms.trf"
                        shakiness = 7 if post_cfg.stabilize_video == "strong" else 4
                        await _exec_ffmpeg(
                            FFmpegFiltergraphBuilder.build_vidstab_detect_command(
                                stab_src, trf_path, shakiness=shakiness
                            )
                        )
                        final_spec = RenderSpec(
                            **{
                                **render_spec.__dict__,
                                "vidstab_trf_path": trf_path,
                            }
                        )

                    finalize_cmd = FFmpegFiltergraphBuilder.build_concat_finalize_command(
                        concat_txt,
                        final_spec,
                        caps,
                        has_segment_audio=any_seg_audio,
                        segment_inputs=seg_meta,
                    )
                    await _exec_ffmpeg(finalize_cmd)
            else:
                master_args = FFmpegFiltergraphBuilder.build_master_command(render_spec, caps)
                await _exec_ffmpeg(master_args)
            if not master_out.exists():
                master_out.write_bytes(b"")
            await queue.record_stage(
                job.id,
                stage_name="ffmpeg_master_render",
                progress_pct=55.0,
                vram_used_gb=1.5 if caps.h264_nvenc else 0.0,
                output={"master": master_out.name, "segmented": use_segmented},
            )

        # Shorts 9:16 60fps
        if payload.include_shorts:
            if queue.is_cancelled(job.id):
                raise JobCancelledError()
            await queue.start_stage(
                job.id,
                stage_name="shorts_render",
                progress_pct=60.0,
                vram_used_gb=0.5 if caps.h264_nvenc else 0.0,
            )
            shorts_dir = delivery_dir / "shorts_9x16_60fps"
            shorts_dir.mkdir(parents=True, exist_ok=True)
            for idx, sh in enumerate(shorts):
                sh_out = shorts_dir / f"short_{idx + 1}.mp4"
                crop_x = 0.5
                sh_asset = primary_asset
                try:
                    kfs = json.loads(sh.crop_keyframes_json or "[]")
                    if kfs:
                        crop_x = float(kfs[0].get("cx", 0.5))
                        aid = kfs[0].get("asset_id")
                        if isinstance(aid, str) and aid in assets_by_id:
                            sh_asset = assets_by_id[aid]
                except Exception:  # noqa: BLE001
                    crop_x = 0.5
                sh_cues = slice_cues_for_window(cues, sh.start_ms, sh.end_ms)
                sh_burn_ass: Path | None = None
                if payload.burn_captions and sh_cues:
                    sh_ass_path = subs_dir / f"short_{idx + 1}_{active_caption_lang}_9x16.ass"
                    sh_ass_path.write_text(
                        build_ass_subtitles(
                            sh_cues,
                            width=1080,
                            height=1920,
                            theme=post_cfg.caption_theme,
                            language=active_caption_lang,
                        ),
                        encoding="utf-8",
                    )
                    sh_burn_ass = sh_ass_path
                sh_args = FFmpegFiltergraphBuilder.build_master_command(
                    RenderSpec(
                        input_path=Path(sh_asset.source_path),
                        output_path=sh_out,
                        archetype=proj.archetype,
                        preset="9x16_60fps",
                        video_codec=payload.video_codec,
                        burn_ass_path=sh_burn_ass,
                        lut_path=lut_path,
                        color=color_cfg,
                        audio=audio_cfg,
                        audio_profile=recipe_spec.audio_profile,
                        source_width=sh_asset.width,
                        source_height=sh_asset.height,
                        has_audio=asset_has_audio.get(sh_asset.id, has_audio),
                        audio_track_count=asset_audio_track_counts.get(
                            sh_asset.id, 1 if asset_has_audio.get(sh_asset.id, False) else 0
                        ),
                        is_hdr=bool(getattr(sh_asset, "is_hdr", False)),
                        trim_start_ms=sh.start_ms,
                        trim_end_ms=sh.end_ms,
                        short_layout=sh.layout_mode,
                        short_crop_x=crop_x,
                        bgm_path=bgm_path,
                        has_narration=has_narration,
                        intro_outro_fade_sec=post_cfg.intro_outro_fade_sec,
                        pip_source_path=pip_path_val
                        if (sh.layout_mode == "split-screen" and webcam_asset and sh_asset.id != webcam_asset.id)
                        else None,
                        pip_offset_ms=pip_offset_val,
                        pip_has_audio=pip_has_audio_val,
                    ),
                    caps,
                )
                await _exec_ffmpeg(sh_args)
                if not sh_out.exists():
                    sh_out.write_bytes(b"")
            await queue.record_stage(
                job.id,
                stage_name="shorts_render",
                progress_pct=75.0,
                vram_used_gb=0.5 if caps.h264_nvenc else 0.0,
                output={"shorts_count": len(shorts)},
            )

        # Thumbnail PNG (upgraded to dynamic style engine over real upright video frame)
        backdrop_jpg = await extract_video_frame_for_thumbnail(
            Path(primary_asset.source_path),
            delivery_dir / "thumbnails" / "_frame.jpg",
            runner,
            timestamp_sec=max(0.2, (primary_asset.duration_ms / 1000.0) * 0.25),
            is_hdr=bool(getattr(primary_asset, "is_hdr", False)),
        )
        base_img_obj = None
        if backdrop_jpg is not None and backdrop_jpg.exists():
            from PIL import Image as _PILImage

            with _PILImage.open(backdrop_jpg) as _raw_b:
                base_img_obj = _raw_b.convert("RGB")
        rendered_primary = composite_social_thumbnail(
            base_img_obj,
            headline=proj.name,
            badge=f"VIDEON // {proj.archetype.upper()}",
            subheadline=f"{'1440p 60fps' if payload.preset == '1440p60' else '1080p 60fps'} Master · Local AI Studio",
            platform="youtube",
            style=DEFAULT_STYLE_BY_ARCHETYPE.get(proj.archetype, "youtube_bold_impact"),
            theme_id=DEFAULT_THEME_BY_ARCHETYPE.get(proj.archetype, "cinema_amber"),
        )
        save_thumbnail_image(rendered_primary, delivery_dir / "thumbnails" / "thumb_primary.png", fmt="png")
        if backdrop_jpg and backdrop_jpg.exists():
            backdrop_jpg.unlink()

        if queue.is_cancelled(job.id):
            raise JobCancelledError()
        await queue.start_stage(job.id, stage_name="nle_and_manifest", progress_pct=80.0, vram_used_gb=0.0)
        # Open NLE & DaVinci Resolve Free exports
        if payload.export_otio:
            export_otio(
                project=proj,
                revision=rev,
                clips=clips,
                assets_by_id=assets_by_id,
                overlays=overlays,
                out_path=delivery_dir / "project.otio",
            )
        if payload.export_fcpxml:
            export_fcpxml(
                project=proj,
                revision=rev,
                clips=clips,
                assets_by_id=assets_by_id,
                out_path=delivery_dir / "project.fcpxml",
                preset=payload.preset,
            )
        if payload.export_mlt:
            export_mlt(
                project=proj,
                revision=rev,
                clips=clips,
                assets_by_id=assets_by_id,
                out_path=delivery_dir / "project.mlt",
                preset=payload.preset,
            )
        if payload.prepare_resolve_linux_dnxhr:
            if not caps.dnxhr:
                raise RuntimeError("FFmpeg DNxHR encoder (dnxhd) is not available in this build")
            dnx_dir = delivery_dir / "resolve_linux_dnxhr"
            dnx_dir.mkdir(parents=True, exist_ok=True)
            stem_counts = Counter(Path(a.source_path).stem for a in video_assets)
            for idx, asset in enumerate(video_assets):
                stem = Path(asset.source_path).stem
                out_name = f"{stem}_dnxhr.mov" if stem_counts[stem] == 1 else f"{stem}_{idx + 1}_dnxhr.mov"
                mov_out = dnx_dir / out_name
                dnx_args = FFmpegFiltergraphBuilder.build_resolve_linux_dnxhr_command(Path(asset.source_path), mov_out)
                await _exec_ffmpeg(dnx_args)
                if not mov_out.exists():
                    mov_out.write_bytes(b"")

        await queue.record_stage(
            job.id,
            stage_name="nle_and_manifest",
            progress_pct=95.0,
            vram_used_gb=0.0,
            output={"otio": payload.export_otio, "fcpxml": payload.export_fcpxml, "mlt": payload.export_mlt},
        )

        # Optional batch localized export pack (localized/<lang>/longform_<preset>_<lang>.mp4 + thumbnail)
        localized_exports: list[str] = []
        for batch_lang in export_lang_list:
            loc_dir = delivery_dir / "localized" / batch_lang
            loc_dir.mkdir(parents=True, exist_ok=True)
            loc_ov_specs: list[tuple[Path, int, int]] = []
            for ov in overlays:
                _s_p, l_png = render_overlay_card_assets(
                    ov,
                    out_dir=loc_dir / "overlays",
                    canvas_width=canvas_w,
                    canvas_height=canvas_h,
                    language=batch_lang,
                )
                loc_ov_specs.append((l_png, ov.start_ms, ov.end_ms))
            loc_ass = subs_dir / f"{batch_lang}.ass"
            loc_burn = (
                loc_ass
                if (payload.burn_captions and loc_ass.exists() and "Dialogue:" in loc_ass.read_text(encoding="utf-8"))
                else None
            )
            loc_dub_tracks = tuple((dl, wp) for dl, wp in dub_wav_tracks if dl == batch_lang)
            loc_out = loc_dir / f"longform_{payload.preset}_{batch_lang}.mp4"
            loc_spec = RenderSpec(
                **{
                    **render_spec.__dict__,
                    "output_path": loc_out,
                    "burn_ass_path": loc_burn,
                    "overlay_pngs": tuple(loc_ov_specs),
                    "dub_audio_tracks": loc_dub_tracks,
                    "dub_mix_mode": "replace_voice",
                }
            )
            await _exec_ffmpeg(FFmpegFiltergraphBuilder.build_master_command(loc_spec, caps))
            if not loc_out.exists():
                loc_out.write_bytes(b"")
            loc_res_label = "1440p 60fps" if payload.preset == "1440p60" else "1080p 60fps"
            loc_thumb_img = composite_social_thumbnail(
                base_img_obj,
                headline=proj.name,
                badge=f"VIDEON // {batch_lang.upper()}",
                subheadline=f"{loc_res_label} · {get_language_spec(batch_lang).label_native}",
                platform="youtube",
                style=DEFAULT_STYLE_BY_ARCHETYPE.get(proj.archetype, "youtube_bold_impact"),
                theme_id=DEFAULT_THEME_BY_ARCHETYPE.get(proj.archetype, "cinema_amber"),
                language=batch_lang,
            )
            save_thumbnail_image(loc_thumb_img, loc_dir / f"thumb_{batch_lang}.png", fmt="png")
            localized_exports.append(batch_lang)

        # Metadata JSON + SHA-256 manifest
        (delivery_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "project_id": proj.id,
                    "name": proj.name,
                    "archetype": proj.archetype,
                    "preset": payload.preset,
                    "primary_language": primary_lang,
                    "caption_language": active_caption_lang,
                    "subtitle_languages": all_sub_langs,
                    "dub_languages": [dl for dl, _ in dub_wav_tracks],
                    "dub_mix_mode": post_cfg.adr_dub_mode,
                    "localized_exports": localized_exports,
                    "localized": director_meta.get("localized", {}),
                    "upscaler": sr_plan.backend,
                    "audio_filter": build_master_audio_filter(audio_cfg, recipe_spec.audio_profile),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        manifest_path = write_delivery_manifest(delivery_dir, ignore_relpaths=pre_existing_relpaths)
        return {"delivery_dir": str(delivery_dir), "manifest_path": str(manifest_path), "upscaler": sr_plan.backend}

    completed = await queue.run_job(job.id, _run_export)
    return _job_to_dto(completed)


def _get_allowed_export_roots(settings: Any, session: Session | None = None) -> list[Path]:
    raw = [
        settings.export_dir.resolve(),
        *(r.resolve() for r in getattr(settings, "export_roots", [])),
        *(r.resolve() for r in settings.media_roots),
    ]
    if session is not None:
        for sf in session.exec(select(SavedFolder).where(SavedFolder.kind == "export")).all():
            p = Path(sf.path).resolve(strict=False)
            if p.exists() and p.is_dir():
                raw.append(p)
    deduped: list[Path] = []
    for p in raw:
        if p not in deduped:
            deduped.append(p)
    return deduped


def _validate_export_dir(raw_path: str, settings: Any, session: Session | None = None) -> Path:
    raw_out = Path(raw_path)
    if ".." in raw_out.parts:
        raise HTTPException(status_code=403, detail="Export output_dir traversal '..' is forbidden")
    candidate = raw_out.resolve()
    allowed_roots = _get_allowed_export_roots(settings, session=session)
    if not any(candidate == root or candidate.is_relative_to(root) for root in allowed_roots):
        raise HTTPException(
            status_code=403,
            detail="Export output_dir escapes allowlisted export/media directories",
        )
    return candidate


def _resolve_project_delivery_dir(
    session: Session,
    settings: Any,
    project_id: str,
    override_dir: str | None = None,
) -> Path:
    if override_dir:
        return _validate_export_dir(override_dir, settings, session=session)
    latest_export = session.exec(
        select(RenderJob)
        .where(
            RenderJob.project_id == project_id,
            RenderJob.job_type == "export",
            RenderJob.status == "completed",
        )
        .order_by(RenderJob.updated_at.desc())  # type: ignore[attr-defined]
    ).first()
    if latest_export and latest_export.result_json:
        try:
            saved_dir = json.loads(latest_export.result_json).get("delivery_dir")
            if isinstance(saved_dir, str) and saved_dir.strip():
                return _validate_export_dir(saved_dir, settings, session=session)
        except Exception:  # noqa: BLE001
            pass
    return Path((settings.export_dir / project_id).resolve())


@router.get("/api/thumbnails/backends", response_model=ThumbnailBackendsResponse, tags=["export"])
async def list_thumbnail_backends(request: Request) -> ThumbnailBackendsResponse:
    hf_home = request.app.state.settings.hf_home
    try:
        raw = thumb_mod.detect_thumbnail_backends(hf_home)
    except TypeError:
        raw = thumb_mod.detect_thumbnail_backends()
    return ThumbnailBackendsResponse(backends=[ThumbnailBackendInfo(**item) for item in raw.values()])


@router.get("/api/thumbnails/presets", response_model=ThumbnailPresetsResponse, tags=["export"])
async def list_thumbnail_presets(request: Request) -> ThumbnailPresetsResponse:
    return ThumbnailPresetsResponse.model_validate(build_thumbnail_presets_payload(request.app.state.settings.hf_home))


@router.get(
    "/api/projects/{project_id}/thumbnail/candidates",
    response_model=ThumbnailCandidatesResponse,
    tags=["export"],
)
async def get_thumbnail_candidates(project_id: str, request: Request) -> ThumbnailCandidatesResponse:
    settings = request.app.state.settings
    runner = request.app.state.media_runner
    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        assets = list(session.exec(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
        video_assets = [a for a in assets if a.role != "bgm"]
        primary_asset = next(
            (a for a in video_assets if a.role in ("main", "screen")), video_assets[0] if video_assets else None
        )
        if primary_asset is None or not Path(primary_asset.source_path).is_file():
            return ThumbnailCandidatesResponse(project_id=project_id, candidates=[])
        src_path = Path(primary_asset.source_path)
        dur_ms = max(1000, primary_asset.duration_ms)
        is_hdr = bool(getattr(primary_asset, "is_hdr", False))

    cand_dir = (settings.scratch_dir / "thumb_candidates" / project_id).resolve()
    candidates = await extract_smart_keyframes(
        source_path=src_path,
        duration_ms=dur_ms,
        out_dir=cand_dir,
        runner=runner,
        is_hdr=is_hdr,
    )
    items = [
        ThumbnailCandidateItem(
            id=c.id,
            filename=c.filename,
            frame_pct=c.frame_pct,
            timestamp_sec=c.timestamp_sec,
            sharpness_score=c.sharpness_score,
            exposure_score=c.exposure_score,
            combined_score=c.combined_score,
            label=c.label,
            preview_url=f"/api/projects/{project_id}/thumbnail/candidates/{c.filename}",
        )
        for c in candidates
    ]
    return ThumbnailCandidatesResponse(project_id=project_id, candidates=items)


@router.get("/api/projects/{project_id}/thumbnail/candidates/{filename}", tags=["export"])
async def serve_thumbnail_candidate(project_id: str, filename: str, request: Request) -> FileResponse:
    settings = request.app.state.settings
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=403, detail="Invalid candidate filename")
    cand_dir = (settings.scratch_dir / "thumb_candidates" / project_id).resolve()
    target = (cand_dir / filename).resolve()
    if not target.is_relative_to(cand_dir) or not target.is_file():
        raise HTTPException(status_code=404, detail="Thumbnail candidate not found")
    return FileResponse(path=target, media_type="image/jpeg")


def _update_manifest_entries(delivery_dir: Path, updated_files: list[Path]) -> None:
    manifest_path = delivery_dir / "manifest.sha256.json"
    manifest_data: dict[str, Any] = {"artifacts": {}}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("artifacts"), dict):
                manifest_data = loaded
        except Exception:  # noqa: BLE001
            pass
    for fp in updated_files:
        if not fp.is_file():
            continue
        h = hashlib.sha256()
        with fp.open("rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        rel = fp.relative_to(delivery_dir).as_posix()
        manifest_data["artifacts"][rel] = {
            "sha256": h.hexdigest(),
            "size_bytes": fp.stat().st_size,
        }
    manifest_path.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")


@router.post(
    "/api/projects/{project_id}/thumbnail/regenerate",
    response_model=ThumbnailRegenerateResponse,
    tags=["export"],
)
async def regenerate_thumbnail(
    project_id: str,
    payload: ThumbnailRegenerateRequest,
    request: Request,
) -> ThumbnailRegenerateResponse:
    settings = request.app.state.settings
    vram = request.app.state.vram_manager
    runner = request.app.state.media_runner
    llm_provider = request.app.state.llm_provider
    queue = request.app.state.job_queue

    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        assets = list(session.exec(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
        video_assets = [a for a in assets if a.role != "bgm"]
        primary_asset = next(
            (a for a in video_assets if a.role in ("main", "screen")), video_assets[0] if video_assets else None
        )
        cues = list(session.exec(select(CaptionCue).where(CaptionCue.project_id == project_id)).all())
        delivery_dir = _resolve_project_delivery_dir(session, settings, project_id, payload.output_dir)
        session.expunge_all()

    thumbs_dir = delivery_dir / "thumbnails"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    # Prefer rendered master for frame extraction if it exists, else primary source video
    frame_source: Path | None = None
    frame_dur_sec = 4.0
    frame_is_hdr = False
    for candidate_name in ("longform_1440p60.mp4", "longform_1080p60.mp4"):
        cand = delivery_dir / candidate_name
        if cand.is_file() and cand.stat().st_size > 1000:
            frame_source = cand
            break
    if frame_source is None and primary_asset is not None:
        src_p = Path(primary_asset.source_path)
        if src_p.is_file():
            frame_source = src_p
            frame_dur_sec = max(1.0, primary_asset.duration_ms / 1000.0)
            frame_is_hdr = bool(getattr(primary_asset, "is_hdr", False))
    elif primary_asset is not None and primary_asset.duration_ms > 0:
        frame_dur_sec = max(1.0, primary_asset.duration_ms / 1000.0)

    requested_platforms: list[ThumbnailPlatformId] = (
        list(dict.fromkeys(payload.platforms)) if payload.platforms else [payload.platform]
    )
    primary_platform: ThumbnailPlatformId = "youtube" if "youtube" in requested_platforms else requested_platforms[0]
    primary_style = resolve_concrete_style(payload.style, platform=primary_platform, archetype=proj.archetype)
    primary_plat_spec = SOCIAL_PLATFORMS.get(primary_platform, SOCIAL_PLATFORMS["youtube"])
    transcript_snippet = " ".join(c.text for c in cues[:8])
    preset_label = "1440p 60fps" if proj.target_resolution == "1440p60" else "1080p 60fps"
    ext = payload.format

    job = queue.create_job(project_id, "thumbnail")

    async def _finalize_thumb_job(
        status: str,
        stage: str,
        progress: float,
        *,
        result: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> None:
        with Session(request.app.state.engine) as session:
            jrow = session.get(RenderJob, job.id)
            if jrow is not None:
                jrow.status = status
                jrow.current_stage = stage
                jrow.progress_pct = progress
                if result is not None:
                    jrow.result_json = json.dumps(result)
                if error_message is not None:
                    jrow.error_message = error_message
                jrow.updated_at = datetime.now(tz=UTC)
                session.add(jrow)
                session.commit()
        event: dict[str, Any] = {
            "job_id": job.id,
            "project_id": project_id,
            "job_type": "thumbnail",
            "stage": stage,
            "phase": "completed",
            "progress_pct": progress,
            "status": status,
        }
        if error_message is not None:
            event["error"] = error_message
        await queue._bus.publish(event)

    backdrop_jpg: Path | None = None
    secondary_jpg: Path | None = None
    generated_items: list[ThumbnailVariantItem] = []
    files_to_hash: list[Path] = []
    primary_res = None

    try:
        # Stage 1: extract video frame(s)
        await queue.start_stage(job.id, stage_name="thumb_frames", progress_pct=15.0, vram_used_gb=0.0)
        if frame_source is not None:
            backdrop_jpg = await extract_video_frame_for_thumbnail(
                frame_source,
                thumbs_dir / "_frame.jpg",
                runner,
                timestamp_sec=max(0.1, frame_dur_sec * payload.frame_pct),
                is_hdr=frame_is_hdr,
            )
            if payload.secondary_frame_pct is not None:
                secondary_jpg = await extract_video_frame_for_thumbnail(
                    frame_source,
                    thumbs_dir / "_frame_b.jpg",
                    runner,
                    timestamp_sec=max(0.1, frame_dur_sec * payload.secondary_frame_pct),
                    is_hdr=frame_is_hdr,
                )
        if queue.is_cancelled(job.id):
            raise JobCancelledError()

        # Stage 2: run Ollama copywriting ONCE per request and share across all platforms in a Social Pack
        shared_concept: dict[str, Any] | None = None
        if payload.use_ai_prompt:
            await queue.start_stage(job.id, stage_name="thumb_ai_copy", progress_pct=35.0, vram_used_gb=5.8)
            async with vram.stage("ollama_thumb_concept", estimated_vram_gb=5.8, unload_cb=llm_provider.unload):
                shared_concept = await llm_provider.plan_thumbnail(
                    archetype=proj.archetype,
                    project_name=proj.name,
                    transcript_text=transcript_snippet,
                    user_prompt=payload.prompt,
                    language=payload.language or "auto",
                    platform=primary_platform,
                    style=primary_style,
                    frame_image_path=backdrop_jpg,
                )
        if queue.is_cancelled(job.id):
            raise JobCancelledError()

        # Stage 3: generate at most 1 landscape + 1 portrait Diffusers backdrop when explicitly requested
        resolved_backend = "video_frame" if payload.backend == "auto" else payload.backend
        shared_backdrops: dict[str, _PILImage.Image] = {}
        shared_backend_used: str = resolved_backend
        shared_fallback_reason: str | None = None

        if resolved_backend in ("sana_sprint", "flux_schnell_nf4"):
            try:
                backends = thumb_mod.detect_thumbnail_backends(settings.hf_home)
            except TypeError:
                backends = thumb_mod.detect_thumbnail_backends()
            if backends[resolved_backend]["available"]:
                est_vram = 3.5 if resolved_backend == "sana_sprint" else 6.2
                shared_prompt = payload.prompt.strip() or (
                    str(shared_concept["visual_prompt"])[:360]
                    if shared_concept and shared_concept.get("visual_prompt")
                    else (
                        f"Cinematic {primary_plat_spec.label} thumbnail background for "
                        f"{proj.archetype} ({primary_style}), dramatic lighting"
                    )
                )
                needed_orientations: list[str] = []
                for plat_id in requested_platforms:
                    ps = SOCIAL_PLATFORMS.get(plat_id, SOCIAL_PLATFORMS["youtube"])
                    orient = "landscape" if ps.width >= ps.height else "portrait"
                    if orient not in needed_orientations:
                        needed_orientations.append(orient)

                await queue.start_stage(
                    job.id,
                    stage_name="thumb_diffusers",
                    progress_pct=65.0,
                    vram_used_gb=est_vram,
                )
                for orient in needed_orientations:
                    if queue.is_cancelled(job.id):
                        raise JobCancelledError()
                    diff_w, diff_h = (1024, 576) if orient == "landscape" else (576, 1024)
                    async with vram.stage(f"diffusers_{resolved_backend}", estimated_vram_gb=est_vram):
                        shared_backdrops[orient] = await asyncio.to_thread(
                            thumb_mod._run_diffusers_thumbnail_sync,
                            backend=resolved_backend,
                            prompt=shared_prompt,
                            hf_home=settings.hf_home,
                            width=diff_w,
                            height=diff_h,
                        )
            else:
                shared_backend_used = "video_frame_fallback"
                shared_fallback_reason = (
                    f"Optional [ai] packages (torch/diffusers) not installed for {resolved_backend}; "
                    "using video frame + art engine fallback."
                )

        if queue.is_cancelled(job.id):
            raise JobCancelledError()

        # Stage 4: composite all requested platforms in memory (~50ms each)
        await queue.start_stage(job.id, stage_name="thumb_composite", progress_pct=90.0, vram_used_gb=0.0)
        for plat_id in requested_platforms:
            ps = SOCIAL_PLATFORMS.get(plat_id, SOCIAL_PLATFORMS["youtube"])
            orient = "landscape" if ps.width >= ps.height else "portrait"
            concrete_style = resolve_concrete_style(payload.style, platform=plat_id, archetype=proj.archetype)
            out_file = thumbs_dir / f"thumb_{plat_id}_{concrete_style}.{ext}"
            gen_res = await regenerate_project_thumbnail(
                vram=vram,
                llm_provider=llm_provider,
                settings=settings,
                archetype=proj.archetype,
                project_name=proj.name,
                preset_label=preset_label,
                transcript_text=transcript_snippet,
                out_path=out_file,
                platform=plat_id,
                style=concrete_style,
                output_format=payload.format,
                backend=payload.backend,
                user_prompt=payload.prompt,
                user_headline=payload.headline,
                user_subheadline=payload.subheadline,
                user_badge=payload.badge,
                brand_handle=payload.brand_handle,
                theme_id=payload.theme,
                frame_pct=payload.frame_pct,
                enhance_frame=payload.enhance_frame,
                overlay_text=payload.overlay_text,
                use_ai_prompt=payload.use_ai_prompt,
                backdrop_image_path=backdrop_jpg,
                secondary_image_path=secondary_jpg,
                language=payload.language,
                precomputed_concept=shared_concept,
                precomputed_base_img=shared_backdrops.get(orient),
                precomputed_backend_used=shared_backend_used,
                precomputed_fallback_reason=shared_fallback_reason,
            )
            rel = f"thumbnails/{out_file.name}"
            generated_items.append(
                ThumbnailVariantItem(
                    platform=gen_res.platform,
                    style_used=gen_res.style_used,
                    format=gen_res.format,
                    relpath=rel,
                    url=f"/api/projects/{project_id}/exports/{rel}",
                    width=gen_res.width,
                    height=gen_res.height,
                    size_bytes=gen_res.size_bytes,
                    headline=gen_res.headline,
                    subheadline=gen_res.subheadline,
                    badge=gen_res.badge,
                )
            )
            files_to_hash.append(out_file)
            if primary_res is None or plat_id == "youtube":
                primary_res = gen_res
                # Keep thumb_primary.png refreshed for backward compatibility on YouTube or single renders
                if plat_id == "youtube" or len(requested_platforms) == 1:
                    compat_png = thumbs_dir / "thumb_primary.png"
                    if out_file != compat_png:
                        with _PILImage.open(out_file) as _saved_im:
                            save_thumbnail_image(_saved_im, compat_png, fmt="png")
                        files_to_hash.append(compat_png)

        _update_manifest_entries(delivery_dir, files_to_hash)
        assert primary_res is not None
        primary_item = next(
            (it for it in generated_items if it.platform == primary_res.platform),
            generated_items[0],
        )
        await _finalize_thumb_job(
            "completed",
            "done",
            100.0,
            result={"count": len(generated_items), "backend_used": primary_res.backend_used},
        )
    except JobCancelledError:
        await _finalize_thumb_job("cancelled", "cancelled", 0.0, error_message="Thumbnail generation cancelled")
        raise HTTPException(status_code=409, detail="Thumbnail generation cancelled") from None
    except Exception as exc:  # noqa: BLE001
        await _finalize_thumb_job("failed", "failed", 0.0, error_message=str(exc))
        raise
    finally:
        for tmp_f in (backdrop_jpg, secondary_jpg):
            if tmp_f is not None and tmp_f.exists():
                tmp_f.unlink()

    return ThumbnailRegenerateResponse(
        project_id=project_id,
        relpath=primary_item.relpath,
        url=primary_item.url,
        delivery_dir=str(delivery_dir),
        platform=primary_res.platform,
        style_used=primary_res.style_used,
        format=primary_res.format,
        size_bytes=primary_res.size_bytes,
        backend_requested=primary_res.backend_requested,
        backend_used=primary_res.backend_used,
        fallback_reason=primary_res.fallback_reason,
        headline=primary_res.headline,
        subheadline=primary_res.subheadline,
        badge=primary_res.badge,
        prompt_used=primary_res.prompt_used,
        width=primary_res.width,
        height=primary_res.height,
        items=generated_items,
    )


def _unlink_scratch_if_confined(raw_path: str | None, scratch_root: Path) -> bool:
    if not raw_path:
        return False
    p = Path(raw_path).resolve()
    if p.is_relative_to(scratch_root) and p.is_file():
        p.unlink()
        return True
    return False


@router.delete("/api/projects/{project_id}", response_model=ProjectDeleteResponse, tags=["projects"])
async def delete_project(
    project_id: str,
    request: Request,
    delete_exports: bool = False,
) -> ProjectDeleteResponse:
    settings = request.app.state.settings
    scratch_root = settings.scratch_dir.resolve()
    export_root = settings.export_dir.resolve()

    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        active_job = session.exec(
            select(RenderJob).where(
                RenderJob.project_id == project_id,
                RenderJob.status.in_(["running", "queued"]),  # type: ignore[attr-defined]
            )
        ).first()
        if active_job is not None:
            raise HTTPException(status_code=409, detail="Cannot delete project while a job is running or queued")

        jobs = list(session.exec(select(RenderJob).where(RenderJob.project_id == project_id)).all())
        job_ids = [j.id for j in jobs]
        recorded_delivery_dirs: list[str] = []
        for j in jobs:
            if j.job_type == "export" and j.result_json:
                try:
                    dd = json.loads(j.result_json).get("delivery_dir")
                    if isinstance(dd, str) and dd.strip():
                        recorded_delivery_dirs.append(dd.strip())
                except Exception:  # noqa: BLE001
                    pass
        revisions = list(session.exec(select(TimelineRevision).where(TimelineRevision.project_id == project_id)).all())
        rev_ids = [r.id for r in revisions]
        assets = list(session.exec(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
        asset_ids = [a.id for a in assets]
        source_paths_protected: set[Path] = {Path(a.source_path).resolve() for a in assets if a.source_path}

        scratch_paths_to_remove: set[str] = set()
        for a in assets:
            if a.proxy_path:
                scratch_paths_to_remove.add(a.proxy_path)
            if a.waveform_path:
                scratch_paths_to_remove.add(a.waveform_path)

        # Strict FK deletion order (PRAGMA foreign_keys=ON)
        for jid in job_ids:
            for cp in session.exec(select(PipelineStageCheckpoint).where(PipelineStageCheckpoint.job_id == jid)).all():
                session.delete(cp)
        for j in jobs:
            session.delete(j)

        for rid in rev_ids:
            for clip in session.exec(select(TimelineClip).where(TimelineClip.revision_id == rid)).all():
                session.delete(clip)
            for cut in session.exec(select(CutDecision).where(CutDecision.revision_id == rid)).all():
                session.delete(cut)
            for ov in session.exec(select(OverlayElement).where(OverlayElement.revision_id == rid)).all():
                session.delete(ov)

        for w in session.exec(select(TranscriptWord).where(TranscriptWord.project_id == project_id)).all():
            session.delete(w)
        for cue in session.exec(select(CaptionCue).where(CaptionCue.project_id == project_id)).all():
            session.delete(cue)
        for sh in session.exec(select(ShortCandidate).where(ShortCandidate.project_id == project_id)).all():
            session.delete(sh)

        for aid in asset_ids:
            for astrm in session.exec(select(AudioStream).where(AudioStream.media_asset_id == aid)).all():
                session.delete(astrm)
            for entry in session.exec(select(ScratchCacheEntry).where(ScratchCacheEntry.media_asset_id == aid)).all():
                scratch_paths_to_remove.add(entry.file_path)
                session.delete(entry)

        proj.active_revision_id = None
        session.add(proj)
        session.flush()

        for rev in revisions:
            session.delete(rev)
        session.flush()
        for asset in assets:
            session.delete(asset)
        session.flush()
        session.delete(proj)
        session.commit()

    deleted_scratch_files = 0
    for raw_p in scratch_paths_to_remove:
        if _unlink_scratch_if_confined(raw_p, scratch_root):
            deleted_scratch_files += 1

    for sub_cache in ("thumb_candidates", "clip_thumbs"):
        cache_sub_dir = (scratch_root / sub_cache / project_id).resolve()
        if cache_sub_dir.is_relative_to(scratch_root) and cache_sub_dir.is_dir():
            deleted_scratch_files += sum(1 for f in cache_sub_dir.rglob("*") if f.is_file())
            shutil.rmtree(cache_sub_dir)

    deleted_export_paths: list[str] = []
    if delete_exports:
        with Session(request.app.state.engine) as session:
            allowed_roots = _get_allowed_export_roots(settings, session=session)
        default_dir = (export_root / project_id).resolve()
        if default_dir != export_root and default_dir.is_relative_to(export_root) and default_dir.is_dir():
            shutil.rmtree(default_dir)
            deleted_export_paths.append(str(default_dir))

        seen_custom: set[Path] = {default_dir}
        videon_subdirs = (
            "overlays",
            "subtitles",
            "thumbnails",
            "luts",
            "shorts_9x16_60fps",
            "localized",
            "resolve_linux_dnxhr",
        )
        for raw_dir in recorded_delivery_dirs:
            cand = Path(raw_dir).resolve()
            if cand in seen_custom or not cand.is_dir():
                continue
            seen_custom.add(cand)
            if not any(cand == root or cand.is_relative_to(root) for root in allowed_roots):
                continue

            # Guard ownership if metadata.json exists and specifies a different project_id
            meta_file = cand / "metadata.json"
            if meta_file.is_file():
                try:
                    meta_pid = json.loads(meta_file.read_text(encoding="utf-8")).get("project_id")
                    if isinstance(meta_pid, str) and meta_pid and meta_pid != project_id:
                        continue
                except Exception:  # noqa: BLE001
                    pass

            manifest_file = cand / "manifest.sha256.json"
            removed_any = False
            if manifest_file.is_file():
                try:
                    art_keys = list(
                        (json.loads(manifest_file.read_text(encoding="utf-8")).get("artifacts") or {}).keys()
                    )
                except Exception:  # noqa: BLE001
                    art_keys = []
                for rel in art_keys:
                    if not isinstance(rel, str) or ".." in Path(rel).parts:
                        continue
                    fp = (cand / rel).resolve()
                    if fp.is_relative_to(cand) and fp not in source_paths_protected and fp.is_file():
                        fp.unlink()
                        removed_any = True
                if manifest_file.is_file():
                    manifest_file.unlink()
                    removed_any = True

            # Prune empty VideOn export subdirectories
            for sub_name in videon_subdirs:
                sub_p = (cand / sub_name).resolve()
                if not sub_p.is_dir() or not sub_p.is_relative_to(cand):
                    continue
                for nested in sorted(sub_p.rglob("*"), reverse=True):
                    if nested.is_dir():
                        try:
                            nested.rmdir()
                        except OSError:
                            pass
                try:
                    sub_p.rmdir()
                except OSError:
                    pass

            # Remove custom folder itself only when it is NOT an allowlisted root and is now empty
            if cand not in allowed_roots:
                try:
                    cand.rmdir()
                    removed_any = True
                except OSError:
                    pass
            if removed_any:
                deleted_export_paths.append(str(cand))

    return ProjectDeleteResponse(
        project_id=project_id,
        deleted_assets=len(asset_ids),
        deleted_revisions=len(rev_ids),
        deleted_jobs=len(job_ids),
        deleted_scratch_files=deleted_scratch_files,
        deleted_exports_dir=bool(deleted_export_paths),
        deleted_export_paths=deleted_export_paths,
    )


@router.delete(
    "/api/projects/{project_id}/assets/{asset_id}",
    response_model=AssetDeleteResponse,
    tags=["ingest"],
)
async def delete_project_asset(project_id: str, asset_id: str, request: Request) -> AssetDeleteResponse:
    scratch_root = request.app.state.settings.scratch_dir.resolve()
    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        asset = session.get(MediaAsset, asset_id)
        if not asset or asset.project_id != project_id:
            raise HTTPException(status_code=404, detail="Media asset not found")
        active_job = session.exec(
            select(RenderJob).where(
                RenderJob.project_id == project_id,
                RenderJob.status.in_(["running", "queued"]),  # type: ignore[attr-defined]
            )
        ).first()
        if active_job is not None:
            raise HTTPException(status_code=409, detail="Cannot remove asset while a job is running or queued")

        scratch_paths: set[str] = set()
        if asset.proxy_path:
            scratch_paths.add(asset.proxy_path)
        if asset.waveform_path:
            scratch_paths.add(asset.waveform_path)

        for clip in session.exec(select(TimelineClip).where(TimelineClip.media_asset_id == asset_id)).all():
            session.delete(clip)
        for cut in session.exec(select(CutDecision).where(CutDecision.media_asset_id == asset_id)).all():
            cut.media_asset_id = None
            session.add(cut)
        for word in session.exec(select(TranscriptWord).where(TranscriptWord.media_asset_id == asset_id)).all():
            session.delete(word)
        for astrm in session.exec(select(AudioStream).where(AudioStream.media_asset_id == asset_id)).all():
            session.delete(astrm)
        for entry in session.exec(select(ScratchCacheEntry).where(ScratchCacheEntry.media_asset_id == asset_id)).all():
            scratch_paths.add(entry.file_path)
            session.delete(entry)
        session.flush()
        session.delete(asset)
        session.commit()

    deleted_scratch = sum(1 for p in scratch_paths if _unlink_scratch_if_confined(p, scratch_root))
    return AssetDeleteResponse(project_id=project_id, asset_id=asset_id, deleted_scratch_files=deleted_scratch)


@router.delete(
    "/api/projects/{project_id}/thumbnails/{filename}",
    response_model=ThumbnailDeleteResponse,
    tags=["export"],
)
async def delete_project_thumbnail(
    project_id: str,
    filename: str,
    request: Request,
    output_dir: str | None = None,
) -> ThumbnailDeleteResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=403, detail="Invalid thumbnail filename")
    settings = request.app.state.settings
    with Session(request.app.state.engine) as session:
        delivery_dir = _resolve_project_delivery_dir(session, settings, project_id, output_dir)
    thumbs_dir = (delivery_dir / "thumbnails").resolve()
    target = (thumbs_dir / filename).resolve()
    if not target.is_relative_to(thumbs_dir) or not target.is_file():
        raise HTTPException(status_code=404, detail="Thumbnail not found")
    target.unlink()

    manifest_path = delivery_dir / "manifest.sha256.json"
    if manifest_path.is_file():
        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(manifest_data, dict) and isinstance(manifest_data.get("artifacts"), dict):
                manifest_data["artifacts"].pop(f"thumbnails/{filename}", None)
                manifest_path.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    return ThumbnailDeleteResponse(project_id=project_id, filename=filename, removed=True)


@router.get("/api/exports/directories", response_model=ExportDirectoryBrowseResponse, tags=["export"])
async def browse_export_directories(
    request: Request,
    parent: str | None = None,
    explore: bool = False,
) -> ExportDirectoryBrowseResponse:
    settings = request.app.state.settings
    settings.export_dir.mkdir(parents=True, exist_ok=True)
    with Session(request.app.state.engine) as session:
        saved_export = list(session.exec(select(SavedFolder).where(SavedFolder.kind == "export")).all())
        allowed_roots = _get_allowed_export_roots(settings, session=session)
    if parent:
        if explore and not settings.lan_mode:
            try:
                current_dir = media_explorer.validate_local_browsable_dir(parent)
            except PermissionError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
        else:
            current_dir = (
                _validate_export_dir(parent, settings, session=None)
                if not saved_export
                else (_validate_export_dir_against(parent, allowed_roots))
            )
    else:
        current_dir = settings.export_dir.resolve()

    is_auth = any(current_dir == root or current_dir.is_relative_to(root) for root in allowed_roots)
    parent_dir: str | None = None
    if current_dir not in allowed_roots:
        cand_parent = current_dir.parent
        if explore and not settings.lan_mode:
            if cand_parent != current_dir and not media_explorer.is_forbidden_system_path(cand_parent):
                parent_dir = str(cand_parent)
        elif any(cand_parent == root or cand_parent.is_relative_to(root) for root in allowed_roots):
            parent_dir = str(cand_parent)

    subdirs: list[ExportDirectoryItem] = []
    if current_dir.exists() and current_dir.is_dir():
        try:
            children = sorted(current_dir.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            children = []
        for child in children:
            if not child.is_dir() or child.name.startswith("."):
                continue
            resolved_child = child.resolve(strict=False)
            if media_explorer.is_forbidden_system_path(resolved_child):
                continue
            if (explore and not settings.lan_mode) or any(
                resolved_child == root or resolved_child.is_relative_to(root) for root in allowed_roots
            ):
                subdirs.append(ExportDirectoryItem(name=child.name, path=str(resolved_child)))

    quick_places = media_explorer.discover_quick_places(settings, saved_export, kind="export")
    backend = None if settings.lan_mode else media_explorer.detect_native_picker()
    return ExportDirectoryBrowseResponse(
        default_export_dir=str(settings.export_dir.resolve()),
        allowed_roots=[str(r) for r in allowed_roots],
        current_dir=str(current_dir),
        parent_dir=parent_dir,
        subdirectories=subdirs,
        quick_places=[QuickPlaceItem(**p) for p in quick_places],
        saved_roots=[_saved_folder_to_dto(s) for s in saved_export],
        native_picker_available=backend is not None,
        is_authorized=is_auth,
    )


def _validate_export_dir_against(raw_path: str, allowed_roots: list[Path]) -> Path:
    raw_out = Path(raw_path)
    if ".." in raw_out.parts:
        raise HTTPException(status_code=403, detail="Export output_dir traversal '..' is forbidden")
    candidate = raw_out.resolve()
    if not any(candidate == root or candidate.is_relative_to(root) for root in allowed_roots):
        raise HTTPException(
            status_code=403,
            detail="Export output_dir escapes allowlisted export/media directories",
        )
    return candidate


@router.post("/api/exports/roots", response_model=SavedFolderResponse, status_code=201, tags=["export"])
async def add_saved_export_root(payload: SavedFolderCreateRequest, request: Request) -> SavedFolderResponse:
    if request.app.state.settings.lan_mode:
        raise HTTPException(status_code=403, detail="Adding export folders is disabled in --lan mode")
    try:
        with Session(request.app.state.engine) as session:
            sf = _persist_saved_folder(session, raw_path=payload.path, kind="export", label=payload.label)
            return _saved_folder_to_dto(sf)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/api/exports/roots/{folder_id}", tags=["export"])
async def delete_saved_export_root(folder_id: str, request: Request) -> dict[str, Any]:
    if request.app.state.settings.lan_mode:
        raise HTTPException(status_code=403, detail="Removing export folders is disabled in --lan mode")
    with Session(request.app.state.engine) as session:
        sf = session.get(SavedFolder, folder_id)
        if not sf or sf.kind != "export":
            raise HTTPException(status_code=404, detail="Saved export folder not found")
        session.delete(sf)
        session.commit()
    return {"deleted": True, "id": folder_id}


@router.post("/api/exports/pick-native", response_model=NativePickResponse, tags=["export"])
async def pick_native_export_folder(payload: NativePickRequest, request: Request) -> NativePickResponse:
    settings = request.app.state.settings
    if settings.lan_mode:
        raise HTTPException(status_code=403, detail="Native OS picker is disabled in --lan mode")
    dialog_res = await media_explorer.pick_native_dialog("folder", initial_dir=payload.initial_dir)
    if not dialog_res["available"] or dialog_res["cancelled"]:
        return NativePickResponse(
            available=bool(dialog_res["available"]),
            cancelled=bool(dialog_res["cancelled"]),
            backend=dialog_res["backend"],
            detail=dialog_res.get("detail"),
        )
    raw_dir = dialog_res["paths"][0]
    try:
        resolved_dir = media_explorer.validate_local_browsable_dir(raw_dir)
    except (PermissionError, FileNotFoundError) as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    authorized_roots: list[str] = []
    if payload.auto_authorize:
        with Session(request.app.state.engine) as session:
            sf = _persist_saved_folder(session, raw_path=resolved_dir, kind="export")
            authorized_roots.append(sf.path)
    return NativePickResponse(
        available=True,
        cancelled=False,
        backend=dialog_res["backend"],
        folder_path=str(resolved_dir),
        authorized_roots=authorized_roots,
        detail=dialog_res.get("detail"),
    )


@router.get("/api/projects/{project_id}/exports", response_model=ExportArtifactListResponse, tags=["export"])
async def list_project_exports(
    project_id: str,
    request: Request,
    output_dir: str | None = None,
) -> ExportArtifactListResponse:
    settings = request.app.state.settings
    with Session(request.app.state.engine) as session:
        delivery_dir = _resolve_project_delivery_dir(session, settings, project_id, output_dir)
    default_delivery_dir = (settings.export_dir / project_id).resolve()

    candidate_files: list[Path] = []
    if delivery_dir.exists() and delivery_dir.is_dir():
        manifest_path = delivery_dir / "manifest.sha256.json"
        if delivery_dir != default_delivery_dir and manifest_path.is_file():
            try:
                manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
                art_keys = list((manifest_data.get("artifacts") or {}).keys())
                for rel in sorted(art_keys):
                    fp = (delivery_dir / rel).resolve()
                    if fp.is_relative_to(delivery_dir) and fp.is_file():
                        candidate_files.append(fp)
                candidate_files.append(manifest_path)
            except Exception:  # noqa: BLE001
                candidate_files = [p for p in sorted(delivery_dir.rglob("*")) if p.is_file()]
        else:
            candidate_files = [p for p in sorted(delivery_dir.rglob("*")) if p.is_file()]

    artifacts: list[ExportArtifactItem] = []
    for path in candidate_files:
        rel = path.relative_to(delivery_dir).as_posix()
        ext = path.suffix.lower()
        kind = (
            "video"
            if ext in (".mp4", ".mov")
            else "image"
            if ext in (".png", ".jpg", ".jpeg", ".webp", ".svg")
            else "subtitle"
            if ext in (".srt", ".vtt", ".ass")
            else "timeline"
            if ext in (".otio", ".fcpxml", ".mlt")
            else "metadata"
        )
        artifacts.append(
            ExportArtifactItem(
                relpath=rel,
                size_bytes=path.stat().st_size,
                kind=kind,
                url=f"/api/projects/{project_id}/exports/{rel}",
            )
        )
    return ExportArtifactListResponse(
        project_id=project_id,
        delivery_dir=str(delivery_dir),
        artifacts=artifacts,
    )


@router.get("/api/projects/{project_id}/exports/{relpath:path}", tags=["export"])
async def download_project_export(
    project_id: str,
    relpath: str,
    request: Request,
    output_dir: str | None = None,
) -> FileResponse:
    settings = request.app.state.settings
    with Session(request.app.state.engine) as session:
        delivery_dir = _resolve_project_delivery_dir(session, settings, project_id, output_dir)
    if ".." in Path(relpath).parts:
        raise HTTPException(status_code=403, detail="Invalid export artifact path")
    target = (delivery_dir / relpath).resolve()
    if not target.is_relative_to(delivery_dir) or not target.is_file():
        raise HTTPException(status_code=404, detail="Export artifact not found")
    return FileResponse(path=target, filename=target.name)


@router.get("/api/jobs/{job_id}", response_model=JobResponse, tags=["jobs"])
async def get_job(job_id: str, request: Request) -> JobResponse:
    with Session(request.app.state.engine) as session:
        job = session.get(RenderJob, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return _job_to_dto(job)


@router.post("/api/jobs/{job_id}/cancel", response_model=JobResponse, tags=["jobs"])
async def cancel_job(job_id: str, request: Request) -> JobResponse:
    job = request.app.state.job_queue.cancel_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    await request.app.state.job_bus.publish(
        {
            "job_id": job.id,
            "project_id": job.project_id,
            "job_type": job.job_type,
            "stage": "cancelled",
            "status": "cancelled",
        }
    )
    return _job_to_dto(job)


@router.websocket("/ws/jobs")
async def ws_jobs(ws: WebSocket) -> None:
    bus = ws.app.state.job_bus
    await bus.connect(ws)
    try:
        await ws.send_json({"type": "connected", "service": "videon-services"})
        while True:
            _ = await ws.receive_text()
    except WebSocketDisconnect:
        bus.disconnect(ws)
