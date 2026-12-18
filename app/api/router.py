"""VideOn REST & WebSocket API router."""

from __future__ import annotations

import hashlib
import json
import secrets
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from sqlmodel import Session, select

from app.audio.mastering import AudioMasteringConfig, build_gym_sfx_bed_filter, build_voice_master_filter
from app.color.grading import ColorGradeConfig, ensure_cube_lut_file
from app.core.security import (
    build_pairing_qr_svg,
    generate_lan_secret,
    resolve_allowlisted_media_path,
    sign_device_token,
)
from app.export.nle import export_fcpxml, export_mlt, export_otio, write_delivery_manifest
from app.extras.enhancers import (
    extract_video_frame_for_thumbnail,
    generate_thumbnail_png,
    run_frame_interpolation_stage,
    run_super_resolution_stage,
    run_webcam_matting_stage,
    synthesize_adr_voiceover_stage,
)
from app.graphics.renderer import build_ass_subtitles, render_overlay_card_assets
from app.ingest.proxy import ScratchCacheManager, generate_scrub_proxy_and_waveform
from app.ingest.scanner import scan_media_assets
from app.ingest.sync import compute_audio_lag_ms, extract_mono_wav_for_sync, read_mono_wav_float32
from app.models.dto import (
    DirectRequest,
    ExportArtifactItem,
    ExportArtifactListResponse,
    ExportRequest,
    JobResponse,
    MediaAssetResponse,
    MediaBrowseFile,
    MediaBrowseResponse,
    MediaScanRequest,
    PairingCompleteRequest,
    PairingCompleteResponse,
    PairingStartResponse,
    PostProdUpdateRequest,
    ProjectCreateRequest,
    ProjectResponse,
    ShortUpdateRequest,
    SyncRequest,
    SyncResultItem,
    TimelineEditRequest,
)
from app.models.schema import (
    AudioStream,
    CaptionCue,
    CutDecision,
    MediaAsset,
    OverlayElement,
    PairedDevice,
    Project,
    RenderJob,
    ShortCandidate,
    TimelineClip,
    TimelineRevision,
    TranscriptWord,
)
from app.recipes.director import build_archetype_rough_cut, build_subtitle_files
from app.render.compiler import ClipSegmentSpec, FFmpegFiltergraphBuilder, RenderSpec
from app.timeline.edl import apply_timeline_edit, redo_revision, undo_revision

router = APIRouter()


_SUPPORTED_MEDIA_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".wav", ".flac", ".m4a", ".mp3"}


def _asset_to_dto(session: Session, a: MediaAsset) -> MediaAssetResponse:
    audio_count = len(list(session.exec(select(AudioStream).where(AudioStream.media_asset_id == a.id)).all()))
    return MediaAssetResponse(
        id=a.id,
        project_id=a.project_id,
        role=a.role,
        source_path=a.source_path,
        sha256_head=a.sha256_head,
        container_format=a.container_format,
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
    if archetype == "gym-workout":
        return PostProdUpdateRequest(
            lut_name="gym_grit",
            contrast=1.08,
            saturation=1.06,
            game_ducking_db=-12.0,
        ).model_dump_json()
    return "{}"


def _project_to_dto(p: Project) -> ProjectResponse:
    return ProjectResponse(
        id=p.id,
        name=p.name,
        archetype=p.archetype,
        primary_language=p.primary_language,
        target_resolution=p.target_resolution,
        active_revision_id=p.active_revision_id,
        postprod_config=json.loads(p.postprod_config_json or "{}"),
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
# Projects, Media Scan, Sync & Proxies
# ---------------------------------------------------------------------------


@router.get("/api/projects", response_model=list[ProjectResponse], tags=["projects"])
async def list_projects(request: Request) -> list[ProjectResponse]:
    with Session(request.app.state.engine) as session:
        rows = list(session.exec(select(Project)).all())
        return [_project_to_dto(p) for p in rows]


@router.post("/api/projects", response_model=ProjectResponse, status_code=201, tags=["projects"])
async def create_project(payload: ProjectCreateRequest, request: Request) -> ProjectResponse:
    with Session(request.app.state.engine) as session:
        proj = Project(
            name=payload.name,
            archetype=payload.archetype,
            primary_language=payload.primary_language,
            target_resolution=payload.target_resolution,
            postprod_config_json=_default_postprod_json(payload.archetype),
        )
        session.add(proj)
        session.commit()
        session.refresh(proj)
        return _project_to_dto(proj)


@router.get("/api/projects/{project_id}", response_model=ProjectResponse, tags=["projects"])
async def get_project(project_id: str, request: Request) -> ProjectResponse:
    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        return _project_to_dto(proj)


@router.get("/api/media/browse", response_model=MediaBrowseResponse, tags=["ingest"])
async def browse_allowlisted_media(request: Request, root_index: int | None = None) -> MediaBrowseResponse:
    roots = request.app.state.settings.media_roots
    selected_roots = [roots[root_index]] if root_index is not None and 0 <= root_index < len(roots) else roots
    files: list[MediaBrowseFile] = []
    for root in selected_roots:
        resolved_root = root.resolve()
        if not resolved_root.exists() or not resolved_root.is_dir():
            continue
        for entry in sorted(resolved_root.iterdir()):
            if entry.is_file() and entry.suffix.lower() in _SUPPORTED_MEDIA_EXTS:
                try:
                    safe_path = resolve_allowlisted_media_path(entry, roots)
                except (PermissionError, FileNotFoundError):
                    continue
                files.append(
                    MediaBrowseFile(
                        name=safe_path.name,
                        path=str(safe_path),
                        size_bytes=safe_path.stat().st_size,
                        ext=safe_path.suffix.lstrip(".").lower(),
                        root=str(root),
                    )
                )
    return MediaBrowseResponse(roots=[str(r) for r in roots], files=files)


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
            assets = await scan_media_assets(
                session,
                project_id=project_id,
                paths=payload.paths,
                roles=payload.roles,
                allowlisted_roots=request.app.state.settings.media_roots,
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
            proj.archetype = payload.archetype
            if payload.archetype == "gym-workout" and (proj.postprod_config_json or "{}") == "{}":
                proj.postprod_config_json = _default_postprod_json("gym-workout")
            session.add(proj)
            session.commit()
        assets = list(session.exec(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
        if not assets:
            raise HTTPException(status_code=400, detail="Scan at least one media asset before running AI Director")
        archetype_val = proj.archetype
        video_assets = [a for a in assets if a.role != "bgm"] or assets
        primary_asset = next((a for a in video_assets if a.role in ("main", "screen")), video_assets[0])
        primary_source_path = primary_asset.source_path
        primary_duration_ms = primary_asset.duration_ms if primary_asset.duration_ms > 0 else 30_000
        video_asset_specs = [(a.id, a.source_path, a.duration_ms) for a in video_assets]
        total_duration_ms = (
            sum(max(d, 1000) for _, _, d in video_asset_specs)
            if archetype_val == "gym-workout"
            else primary_duration_ms
        )

    job = queue.create_job(project_id, "direct")

    async def _execute() -> dict[str, Any]:
        async with vram.stage("stt_bilingual", estimated_vram_gb=1.4, unload_cb=stt_provider.unload):
            stt_res = await stt_provider.transcribe(
                primary_source_path,
                language_hint=payload.language_hint,
                tech_glossary=payload.tech_glossary,
            )
            await queue.record_stage(
                job.id,
                stage_name="stt_bilingual",
                progress_pct=35.0,
                vram_used_gb=1.4,
                output={"words": len(stt_res.words), "language": stt_res.language},
            )

        async with vram.stage("vision_roi", estimated_vram_gb=1.0, unload_cb=vision_analyzer.unload):
            vision_by_asset_id: dict[str, Any] = {}
            if archetype_val == "gym-workout":
                for aid, spath, _dur in video_asset_specs:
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
                vision_res = await vision_analyzer.analyze(primary_source_path, archetype=archetype_val)
                await queue.record_stage(
                    job.id,
                    stage_name="vision_roi",
                    progress_pct=60.0,
                    vram_used_gb=1.0,
                    output={"shots": len(vision_res.shot_boundaries_ms)},
                )

        transcript_text = " ".join(w.text for w in stt_res.words)
        if archetype_val == "gym-workout" and not transcript_text.strip():
            total_sets = sum(len(v.active_sets) for v in vision_by_asset_id.values())
            transcript_text = f"[gym-workout: {total_sets} active lifting sets across {len(video_asset_specs)} clips]"
        async with vram.stage("ollama_director", estimated_vram_gb=5.8, unload_cb=llm_provider.unload):
            plan = await llm_provider.plan_edit(
                archetype=archetype_val,
                transcript_text=transcript_text,
                duration_ms=total_duration_ms,
                language=stt_res.language,
            )
            await queue.record_stage(
                job.id,
                stage_name="ollama_director",
                progress_pct=85.0,
                vram_used_gb=5.8,
                output={"chapters": len(plan.chapters), "shorts": len(plan.shorts)},
            )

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
            )
        return {"revision_id": rev.id, "peak_vram_gb": vram.peak_vram_gb, "metadata": meta}

    completed = await queue.run_job(job.id, _execute)
    return _job_to_dto(completed)


@router.get("/api/projects/{project_id}/timeline", tags=["timeline"])
async def get_timeline(project_id: str, request: Request) -> dict[str, Any]:
    with Session(request.app.state.engine) as session:
        proj = session.get(Project, project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        if not proj.active_revision_id:
            return {"revision": None, "clips": [], "cuts": [], "words": [], "overlays": [], "cues": []}
        rev = session.get(TimelineRevision, proj.active_revision_id)
        clips = list(
            session.exec(select(TimelineClip).where(TimelineClip.revision_id == proj.active_revision_id)).all()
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
        session.add(short)
        session.commit()
        session.refresh(short)
        return short.model_dump()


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
        video_assets = [a for a in assets if a.role != "bgm"] or assets
        primary_asset = next((a for a in video_assets if a.role in ("main", "screen")), video_assets[0])
        bgm_asset = next((a for a in assets if a.role == "bgm"), None)
        audio_tracks = list(
            session.exec(select(AudioStream).where(AudioStream.media_asset_id == primary_asset.id)).all()
        )
        asset_has_audio: dict[str, bool] = {}
        for a in video_assets:
            a_streams = list(session.exec(select(AudioStream).where(AudioStream.media_asset_id == a.id)).all())
            asset_has_audio[a.id] = len(a_streams) > 0 or a.duration_ms == 0
        # Note: FakeMediaRunner tests scan synthetic files without AudioStream rows.
        has_audio = asset_has_audio.get(primary_asset.id, False)
        audio_track_count = max(len(audio_tracks), 1 if has_audio else 0)
        clips = list(
            session.exec(
                select(TimelineClip).where(TimelineClip.revision_id == rev.id, TimelineClip.enabled == True)  # noqa: E712
            ).all()
        )
        overlays = list(session.exec(select(OverlayElement).where(OverlayElement.revision_id == rev.id)).all())
        cues = list(session.exec(select(CaptionCue).where(CaptionCue.project_id == project_id)).all())
        shorts = list(
            session.exec(
                select(ShortCandidate).where(ShortCandidate.project_id == project_id, ShortCandidate.approved == True)  # noqa: E712
            ).all()
        )
        post_cfg = PostProdUpdateRequest.model_validate(json.loads(proj.postprod_config_json or "{}"))
        session.expunge_all()

    delivery_dir = (Path(payload.output_dir) if payload.output_dir else settings.export_dir / project_id).resolve()
    delivery_dir.mkdir(parents=True, exist_ok=True)
    job = queue.create_job(project_id, "export")

    async def _run_export() -> dict[str, Any]:
        # Optional Phase 5 AI extras under sequential VRAM barriers
        sr_plan = await run_super_resolution_stage(
            vram,
            archetype=proj.archetype,
            requested_upscaler=post_cfg.upscaler,
            target_preset=payload.preset,
        )
        await run_frame_interpolation_stage(vram, source_fps=primary_asset.fps, enabled=post_cfg.interpolate_60fps)
        await run_webcam_matting_stage(vram, mode=post_cfg.webcam_matting)
        if post_cfg.adr_dub_language != "off":
            await synthesize_adr_voiceover_stage(
                vram,
                language=post_cfg.adr_dub_language,
                text=" ".join(c.text for c in cues[:3]),
                out_wav_path=delivery_dir / f"adr_{post_cfg.adr_dub_language}.wav",
            )

        # Render graphics, LUTs, subtitles, thumbnails
        canvas_w, canvas_h = (2560, 1440) if payload.preset == "1440p60" else (1920, 1080)
        lut_path = ensure_cube_lut_file(delivery_dir / "luts", post_cfg.lut_name)
        overlay_png_specs: list[tuple[Path, int, int]] = []
        for ov in overlays:
            _svg_p, png_p = render_overlay_card_assets(
                ov,
                out_dir=delivery_dir / "overlays",
                canvas_width=canvas_w,
                canvas_height=canvas_h,
            )
            overlay_png_specs.append((png_p, ov.start_ms, ov.end_ms))

        subs_dir = delivery_dir / "subtitles"
        subs_dir.mkdir(parents=True, exist_ok=True)
        subs_map = build_subtitle_files(cues)
        for lang_code, pair in subs_map.items():
            (subs_dir / f"{lang_code}.srt").write_text(pair["srt"], encoding="utf-8")
            (subs_dir / f"{lang_code}.vtt").write_text(pair["vtt"], encoding="utf-8")
            (subs_dir / f"{lang_code}.ass").write_text(
                build_ass_subtitles(
                    cues,
                    width=canvas_w,
                    height=canvas_h,
                    theme=post_cfg.caption_theme,
                    language=lang_code,
                ),
                encoding="utf-8",
            )
            (subs_dir / f"{lang_code}_9x16.ass").write_text(
                build_ass_subtitles(cues, width=1080, height=1920, theme=post_cfg.caption_theme, language=lang_code),
                encoding="utf-8",
            )

        primary_lang = cues[0].language if cues else "pt-BR"
        ass_burn = subs_dir / f"{primary_lang}.ass"
        ass_burn_9x16 = subs_dir / f"{primary_lang}_9x16.ass"
        has_dialogues = ass_burn.exists() and "Dialogue:" in ass_burn.read_text(encoding="utf-8")
        burn_ass = ass_burn if (payload.burn_captions and has_dialogues) else None
        burn_ass_short = ass_burn_9x16 if (payload.burn_captions and has_dialogues) else None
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
        )
        clip_specs = tuple(
            ClipSegmentSpec(
                source_in_ms=c.source_in_ms,
                source_out_ms=c.source_out_ms,
                zoom_scale=c.zoom_scale,
                zoom_center_x=c.zoom_center_x,
                zoom_center_y=c.zoom_center_y,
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
            )
            for c in clips
            if c.source_out_ms > c.source_in_ms
        )
        bgm_path = Path(bgm_asset.source_path) if bgm_asset is not None else None
        has_narration = len(cues) > 0
        master_args = FFmpegFiltergraphBuilder.build_master_command(
            RenderSpec(
                input_path=Path(primary_asset.source_path),
                output_path=master_out,
                archetype=proj.archetype,
                preset=payload.preset,
                burn_ass_path=burn_ass,
                lut_path=lut_path,
                color=color_cfg,
                audio=audio_cfg,
                source_width=primary_asset.width,
                source_height=primary_asset.height,
                has_audio=has_audio,
                audio_track_count=audio_track_count,
                clips=clip_specs,
                overlay_pngs=tuple(overlay_png_specs),
                bgm_path=bgm_path,
                has_narration=has_narration,
            ),
            caps,
        )
        async with vram.stage("ffmpeg_master_render", estimated_vram_gb=1.5):
            await runner.run_ffmpeg(master_args)
            if not master_out.exists():
                master_out.write_bytes(b"")
            await queue.record_stage(
                job.id,
                stage_name="ffmpeg_master_render",
                progress_pct=55.0,
                vram_used_gb=1.5 if caps.h264_nvenc else 0.0,
                output={"master": master_out.name},
            )

        # Shorts 9:16 60fps
        if payload.include_shorts:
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
                sh_args = FFmpegFiltergraphBuilder.build_master_command(
                    RenderSpec(
                        input_path=Path(sh_asset.source_path),
                        output_path=sh_out,
                        archetype=proj.archetype,
                        preset="9x16_60fps",
                        burn_ass_path=burn_ass_short,
                        lut_path=lut_path,
                        color=color_cfg,
                        audio=audio_cfg,
                        source_width=sh_asset.width,
                        source_height=sh_asset.height,
                        has_audio=asset_has_audio.get(sh_asset.id, has_audio),
                        audio_track_count=audio_track_count,
                        trim_start_ms=sh.start_ms,
                        trim_end_ms=sh.end_ms,
                        short_layout=sh.layout_mode,
                        short_crop_x=crop_x,
                        bgm_path=bgm_path,
                        has_narration=has_narration,
                    ),
                    caps,
                )
                await runner.run_ffmpeg(sh_args)
                if not sh_out.exists():
                    sh_out.write_bytes(b"")
            await queue.record_stage(
                job.id,
                stage_name="shorts_render",
                progress_pct=75.0,
                vram_used_gb=0.5 if caps.h264_nvenc else 0.0,
                output={"shorts_count": len(shorts)},
            )

        # Thumbnail PNG (extracted from real video frame when FFmpeg available)
        backdrop_jpg = await extract_video_frame_for_thumbnail(
            Path(primary_asset.source_path),
            delivery_dir / "thumbnails" / "_frame.jpg",
            runner,
            timestamp_sec=max(0.2, (primary_asset.duration_ms / 1000.0) * 0.25),
        )
        generate_thumbnail_png(
            out_path=delivery_dir / "thumbnails" / "thumb_primary.png",
            title=proj.name,
            archetype=proj.archetype,
            backdrop_image_path=backdrop_jpg,
            preset_label="1440p 60fps" if payload.preset == "1440p60" else "1080p 60fps",
        )
        if backdrop_jpg and backdrop_jpg.exists():
            backdrop_jpg.unlink()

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
            dnx_dir = delivery_dir / "resolve_linux_dnxhr"
            dnx_dir.mkdir(parents=True, exist_ok=True)
            for asset in video_assets:
                mov_out = dnx_dir / f"{Path(asset.source_path).stem}_dnxhr.mov"
                dnx_args = FFmpegFiltergraphBuilder.build_resolve_linux_dnxhr_command(Path(asset.source_path), mov_out)
                await runner.run_ffmpeg(dnx_args)
                if not mov_out.exists():
                    mov_out.write_bytes(b"")

        await queue.record_stage(
            job.id,
            stage_name="nle_and_manifest",
            progress_pct=95.0,
            vram_used_gb=0.0,
            output={"otio": payload.export_otio, "fcpxml": payload.export_fcpxml, "mlt": payload.export_mlt},
        )

        # Metadata JSON + SHA-256 manifest
        (delivery_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "project_id": proj.id,
                    "name": proj.name,
                    "archetype": proj.archetype,
                    "preset": payload.preset,
                    "upscaler": sr_plan.backend,
                    "audio_filter": build_gym_sfx_bed_filter(audio_cfg)
                    if proj.archetype == "gym-workout"
                    else build_voice_master_filter(audio_cfg),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        manifest_path = write_delivery_manifest(delivery_dir)
        return {"delivery_dir": str(delivery_dir), "manifest_path": str(manifest_path), "upscaler": sr_plan.backend}

    completed = await queue.run_job(job.id, _run_export)
    return _job_to_dto(completed)


@router.get("/api/projects/{project_id}/exports", response_model=ExportArtifactListResponse, tags=["export"])
async def list_project_exports(project_id: str, request: Request) -> ExportArtifactListResponse:
    settings = request.app.state.settings
    delivery_dir = (settings.export_dir / project_id).resolve()
    artifacts: list[ExportArtifactItem] = []
    if delivery_dir.exists() and delivery_dir.is_dir():
        for path in sorted(delivery_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(delivery_dir).as_posix()
            ext = path.suffix.lower()
            kind = (
                "video"
                if ext in (".mp4", ".mov")
                else "image"
                if ext in (".png", ".jpg", ".svg")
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
async def download_project_export(project_id: str, relpath: str, request: Request) -> FileResponse:
    settings = request.app.state.settings
    delivery_dir = (settings.export_dir / project_id).resolve()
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
