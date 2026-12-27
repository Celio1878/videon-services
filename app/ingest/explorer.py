"""Local computer media explorer, bounded deep search, native OS picker, and pre-scan thumbnail cache."""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw

from app.core.config import Settings
from app.ingest.runner import MediaRunner
from app.models.schema import SavedFolder

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".m4v", ".qt", ".webm"}
AUDIO_EXTS = {".wav", ".flac", ".m4a", ".mp3"}
SUPPORTED_MEDIA_EXTS = VIDEO_EXTS | AUDIO_EXTS

_PRUNED_DIR_NAMES = {
    "node_modules",
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "__pycache__",
    ".cache",
    ".npm",
    ".cargo",
    ".ollama",
    ".local",
    ".steam",
    "steam",
    "trash",
    "target",
    "dist",
    "build",
    "appdata",
    "library",
    ".ssh",
    ".gnupg",
    ".aws",
    ".kube",
    ".docker",
    ".pki",
    ".mozilla",
    ".chrome",
    "hf_cache",
    "browse_thumbs",
    "clip_thumbs",
}

_FORBIDDEN_UNIX_PREFIXES = (
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/boot",
    "/root",
    "/sbin",
    "/usr",
    "/var/lib",
    "/var/log",
    "/lib",
    "/lib64",
    "/bin",
    "/run/secrets",
)

_FORBIDDEN_SEGMENTS = {
    ".ssh",
    ".gnupg",
    ".aws",
    ".kube",
    ".docker",
    ".pki",
    ".mozilla",
    ".chrome",
    ".password-store",
}

_BROWSE_THUMB_SEM = asyncio.Semaphore(2)


def is_forbidden_system_path(path: Path) -> bool:
    """Return True if path targets sensitive OS/credential trees or contains traversal."""
    if ".." in path.parts:
        return True
    try:
        resolved = path.resolve(strict=False)
    except OSError:
        return True
    parts_low = {p.lower() for p in resolved.parts}
    if parts_low & _FORBIDDEN_SEGMENTS:
        return True
    posix = resolved.as_posix()
    for prefix in _FORBIDDEN_UNIX_PREFIXES:
        if posix == prefix or posix.startswith(prefix + "/"):
            return True
    return False


def validate_local_browsable_dir(raw_path: str | Path) -> Path:
    """Resolve and validate a safe local directory for localhost explorer/search."""
    candidate = Path(raw_path)
    if ".." in candidate.parts:
        raise PermissionError("Path traversal '..' segments are forbidden")
    if is_forbidden_system_path(candidate):
        raise PermissionError(f"Access to system/credential directory is forbidden: {raw_path}")
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Directory does not exist: {raw_path}") from exc
    if not resolved.is_dir():
        raise FileNotFoundError(f"Not a directory: {raw_path}")
    if is_forbidden_system_path(resolved):
        raise PermissionError(f"Access to system/credential directory is forbidden: {resolved}")
    return resolved


def validate_local_browsable_media_file(raw_path: str | Path) -> Path:
    """Resolve and validate a safe local media file for pre-scan thumbnail preview."""
    candidate = Path(raw_path)
    if ".." in candidate.parts:
        raise PermissionError("Path traversal '..' segments are forbidden")
    if is_forbidden_system_path(candidate):
        raise PermissionError(f"Access to system/credential path is forbidden: {raw_path}")
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Media file does not exist: {raw_path}") from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"Not a file: {raw_path}")
    if is_forbidden_system_path(resolved):
        raise PermissionError(f"Access to system/credential path is forbidden: {resolved}")
    if resolved.suffix.lower() not in SUPPORTED_MEDIA_EXTS:
        raise PermissionError(f"Unsupported media file type: {resolved.suffix}")
    return resolved


def _is_under_any_root(path: Path, roots: list[Path]) -> bool:
    for root in roots:
        if path == root or path.is_relative_to(root):
            return True
    return False


def _discover_mounted_drives() -> list[tuple[str, Path]]:
    drives: list[tuple[str, Path]] = []
    if sys.platform.startswith("linux"):
        user = os.environ.get("USER") or ""
        mount_bases: list[Path] = []
        if user:
            mount_bases.extend([Path("/run/media") / user, Path("/media") / user])
        mount_bases.extend([Path("/media"), Path("/mnt")])
        seen: set[Path] = set()
        for base in mount_bases:
            if not base.exists() or not base.is_dir():
                continue
            try:
                for child in sorted(base.iterdir(), key=lambda p: p.name.lower()):
                    if child.name.startswith(".") or not child.is_dir():
                        continue
                    resolved = child.resolve()
                    if resolved in seen or is_forbidden_system_path(resolved):
                        continue
                    if base in (Path("/media"),) and user and child.name == user:
                        continue
                    seen.add(resolved)
                    drives.append((child.name, resolved))
            except OSError:
                continue
    elif sys.platform == "darwin":
        vols = Path("/Volumes")
        if vols.exists() and vols.is_dir():
            try:
                for child in sorted(vols.iterdir(), key=lambda p: p.name.lower()):
                    if not child.is_dir():
                        continue
                    resolved = child.resolve()
                    if resolved == Path("/") or is_forbidden_system_path(resolved):
                        continue
                    drives.append((child.name, resolved))
            except OSError:
                pass
    elif sys.platform == "win32":
        for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ":
            drive = Path(f"{letter}:\\")
            if drive.exists():
                drives.append((f"{letter}:", drive))
    return drives


def discover_quick_places(
    settings: Settings,
    saved_folders: list[SavedFolder],
    kind: Literal["media", "export"] = "media",
) -> list[dict[str, Any]]:
    """Discover configured roots, SQLite saved folders, home media dirs, and mounted drives."""
    places: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    def _add(pid: str, label: str, path: Path, p_kind: str, folder_id: str | None = None) -> None:
        try:
            resolved = path.resolve(strict=False)
        except OSError:
            return
        if not resolved.exists() or not resolved.is_dir():
            return
        key = str(resolved)
        if key in seen_paths:
            return
        seen_paths.add(key)
        places.append(
            {
                "id": pid,
                "label": label,
                "path": key,
                "kind": p_kind,
                "folder_id": folder_id,
            }
        )

    configured = settings.media_roots if kind == "media" else [settings.export_dir, *settings.export_roots]
    for idx, r in enumerate(configured):
        label = r.name or str(r)
        _add(f"cfg-{idx}-{label}", label, r, "configured")

    for sf in saved_folders:
        if sf.kind != kind:
            continue
        p = Path(sf.path)
        _add(f"saved-{sf.id}", sf.label or p.name or str(p), p, "saved", folder_id=sf.id)

    if not settings.lan_mode:
        home = Path.home()
        for sub in ("Videos", "Downloads", "Desktop", "Documents"):
            cand = home / sub
            if not is_forbidden_system_path(cand):
                _add(f"quick-{sub.lower()}", sub, cand, "quick")
        if not is_forbidden_system_path(home):
            _add("quick-home", "Home", home, "quick")
        for d_label, d_path in _discover_mounted_drives():
            _add(f"drive-{d_label.lower()}", d_label, d_path, "drive")

    return places


def _media_type_for_ext(ext: str) -> Literal["video", "audio"]:
    return "video" if ext.lower() in VIDEO_EXTS else "audio"


def _sort_files(
    files: list[dict[str, Any]],
    sort_by: Literal["newest", "name", "size"],
) -> list[dict[str, Any]]:
    if sort_by == "name":
        return sorted(files, key=lambda f: f["name"].lower())
    if sort_by == "size":
        return sorted(files, key=lambda f: (-int(f["size_bytes"]), f["name"].lower()))
    return sorted(files, key=lambda f: (-int(f["mtime_ms"]), f["name"].lower()))


def _build_breadcrumbs(current_dir: Path) -> list[dict[str, Any]]:
    crumbs: list[dict[str, Any]] = []
    cur: Path | None = current_dir
    for _ in range(6):
        if cur is None or is_forbidden_system_path(cur):
            break
        label = cur.name or str(cur)
        crumbs.append({"name": label, "path": str(cur), "media_count": 0})
        parent = cur.parent
        if parent == cur or is_forbidden_system_path(parent):
            break
        cur = parent
    crumbs.reverse()
    return crumbs


def explore_directory(
    directory: Path,
    *,
    effective_roots: list[Path],
    media_kind: Literal["all", "video", "audio"] = "all",
    sort_by: Literal["newest", "name", "size"] = "newest",
) -> dict[str, Any]:
    """List immediate safe subdirectories and media files inside `directory`."""
    resolved = validate_local_browsable_dir(directory)
    resolved_roots = [r.resolve(strict=False) for r in effective_roots]

    parent_dir: str | None = None
    cand_parent = resolved.parent
    if cand_parent != resolved and not is_forbidden_system_path(cand_parent):
        parent_dir = str(cand_parent)

    subdirs: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []

    try:
        with os.scandir(resolved) as it:
            for entry in it:
                name = entry.name
                if name.startswith("."):
                    continue
                try:
                    if entry.is_dir(follow_symlinks=False):
                        if name.lower() in _PRUNED_DIR_NAMES:
                            continue
                        sub_path = Path(entry.path)
                        if is_forbidden_system_path(sub_path):
                            continue
                        subdirs.append({"name": name, "path": str(sub_path), "media_count": 0})
                    elif entry.is_file(follow_symlinks=False):
                        ext = Path(name).suffix.lower()
                        if ext not in SUPPORTED_MEDIA_EXTS:
                            continue
                        m_type = _media_type_for_ext(ext)
                        if media_kind != "all" and m_type != media_kind:
                            continue
                        st = entry.stat(follow_symlinks=False)
                        f_path = Path(entry.path).resolve(strict=False)
                        if is_forbidden_system_path(f_path):
                            continue
                        files.append(
                            {
                                "name": name,
                                "path": str(f_path),
                                "parent_dir": str(resolved),
                                "size_bytes": int(st.st_size),
                                "mtime_ms": int(st.st_mtime * 1000),
                                "ext": ext.lstrip("."),
                                "media_type": m_type,
                                "is_authorized": _is_under_any_root(f_path, resolved_roots),
                            }
                        )
                except OSError:
                    continue
    except OSError:
        pass

    subdirs.sort(key=lambda d: d["name"].lower())
    files = _sort_files(files, sort_by)

    return {
        "current_dir": str(resolved),
        "parent_dir": parent_dir,
        "is_authorized": _is_under_any_root(resolved, resolved_roots),
        "breadcrumbs": _build_breadcrumbs(resolved),
        "subdirectories": subdirs,
        "files": files,
    }


def _search_media_sync(
    *,
    query: str,
    scope: Literal["folder", "library", "computer"],
    search_roots: list[Path],
    effective_roots: list[Path],
    scratch_dir: Path,
    media_kind: Literal["all", "video", "audio"],
    sort_by: Literal["newest", "name", "size"],
    max_depth: int,
    max_results: int,
    timeout_sec: float,
) -> dict[str, Any]:
    started = time.monotonic()
    tokens = [tok for tok in query.lower().split() if tok]
    resolved_eff = [r.resolve(strict=False) for r in effective_roots]
    resolved_scratch = scratch_dir.resolve(strict=False)

    results: list[dict[str, Any]] = []
    seen_files: set[str] = set()
    visited_dirs: set[tuple[int, int] | str] = set()
    total_scanned_dirs = 0
    truncated = False

    stack: list[tuple[Path, int]] = []
    for r in reversed(search_roots):
        if r.exists() and r.is_dir() and not is_forbidden_system_path(r):
            stack.append((r.resolve(strict=False), 0))

    while stack:
        if len(results) >= max_results or (time.monotonic() - started) >= timeout_sec:
            truncated = True
            break
        cur, depth = stack.pop()
        if cur == resolved_scratch or cur.is_relative_to(resolved_scratch):
            continue
        try:
            dir_stat = cur.stat()
            visit_key: tuple[int, int] | str = (dir_stat.st_dev, dir_stat.st_ino)
        except OSError:
            continue
        if visit_key in visited_dirs:
            continue
        visited_dirs.add(visit_key)
        total_scanned_dirs += 1

        try:
            with os.scandir(cur) as it:
                for entry in it:
                    name = entry.name
                    if name.startswith("."):
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if depth < max_depth and name.lower() not in _PRUNED_DIR_NAMES:
                                child = Path(entry.path)
                                if not is_forbidden_system_path(child):
                                    stack.append((child, depth + 1))
                        elif entry.is_file(follow_symlinks=False):
                            ext = Path(name).suffix.lower()
                            if ext not in SUPPORTED_MEDIA_EXTS:
                                continue
                            m_type = _media_type_for_ext(ext)
                            if media_kind != "all" and m_type != media_kind:
                                continue
                            haystack = f"{name} {cur}".lower()
                            if tokens and not all(tok in haystack for tok in tokens):
                                continue
                            f_path = Path(entry.path).resolve(strict=False)
                            f_key = str(f_path)
                            if f_key in seen_files:
                                continue
                            seen_files.add(f_key)
                            st = entry.stat(follow_symlinks=False)
                            results.append(
                                {
                                    "name": name,
                                    "path": f_key,
                                    "parent_dir": str(cur),
                                    "size_bytes": int(st.st_size),
                                    "mtime_ms": int(st.st_mtime * 1000),
                                    "ext": ext.lstrip("."),
                                    "media_type": m_type,
                                    "is_authorized": _is_under_any_root(f_path, resolved_eff),
                                }
                            )
                            if len(results) >= max_results:
                                truncated = True
                                break
                    except OSError:
                        continue
        except OSError:
            continue

    sorted_files = _sort_files(results, sort_by)
    elapsed_ms = int((time.monotonic() - started) * 1000)
    return {
        "scope": scope,
        "query": query,
        "searched_roots": [str(r) for r in search_roots],
        "files": sorted_files,
        "total_scanned_dirs": total_scanned_dirs,
        "truncated": truncated,
        "elapsed_ms": elapsed_ms,
    }


async def search_computer_media(
    *,
    query: str,
    scope: Literal["folder", "library", "computer"],
    folder_path: str | None,
    effective_roots: list[Path],
    settings: Settings,
    media_kind: Literal["all", "video", "audio"] = "all",
    sort_by: Literal["newest", "name", "size"] = "newest",
    max_depth: int = 6,
    max_results: int = 200,
    timeout_sec: float = 4.0,
    extra_computer_roots: list[Path] | None = None,
) -> dict[str, Any]:
    """Bounded async computer/library/folder media search executed in a worker thread."""
    search_roots: list[Path] = []
    if scope == "folder":
        if folder_path:
            search_roots = [validate_local_browsable_dir(folder_path)]
        elif effective_roots:
            search_roots = [effective_roots[0].resolve(strict=False)]
    elif scope == "library":
        search_roots = [r.resolve(strict=False) for r in effective_roots if r.exists()]
    else:
        if extra_computer_roots is not None:
            search_roots = [r.resolve(strict=False) for r in extra_computer_roots if r.exists()]
        else:
            seen: set[str] = set()
            candidates: list[Path] = []
            home = Path.home()
            for sub in ("Videos", "Downloads", "Desktop", "Documents"):
                candidates.append(home / sub)
            candidates.extend(effective_roots)
            for _label, d_path in _discover_mounted_drives():
                candidates.append(d_path)
            candidates.append(home)
            for cand in candidates:
                try:
                    res = cand.resolve(strict=False)
                except OSError:
                    continue
                key = str(res)
                if key in seen or not res.exists() or not res.is_dir() or is_forbidden_system_path(res):
                    continue
                seen.add(key)
                search_roots.append(res)

    return await asyncio.to_thread(
        _search_media_sync,
        query=query,
        scope=scope,
        search_roots=search_roots,
        effective_roots=effective_roots,
        scratch_dir=settings.scratch_dir,
        media_kind=media_kind,
        sort_by=sort_by,
        max_depth=max_depth,
        max_results=max_results,
        timeout_sec=timeout_sec,
    )


def detect_native_picker() -> str | None:
    """Return available native OS file/folder dialog backend, or None on headless hosts."""
    if sys.platform.startswith("linux"):
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return None
        if shutil.which("zenity"):
            return "zenity"
        if shutil.which("kdialog"):
            return "kdialog"
        return "tkinter"
    if sys.platform == "darwin" and shutil.which("osascript"):
        return "osascript"
    if sys.platform == "win32":
        return "tkinter"
    return None


async def pick_native_dialog(
    mode: Literal["files", "folder"],
    initial_dir: str | None = None,
) -> dict[str, Any]:
    """Open a native OS file or folder selection dialog safely with shell=False."""
    backend = detect_native_picker()
    if backend is None:
        return {
            "available": False,
            "cancelled": True,
            "paths": [],
            "backend": None,
            "detail": "No graphical dialog backend available on this host.",
        }

    start_dir = ""
    if initial_dir:
        try:
            start_dir = str(validate_local_browsable_dir(initial_dir))
        except (PermissionError, FileNotFoundError):
            start_dir = ""

    cmd: list[str]
    if backend == "zenity":
        if mode == "files":
            cmd = [
                "zenity",
                "--file-selection",
                "--multiple",
                "--separator=\n",
                "--title=Select Videos / Audio - VideOn",
                "--file-filter=Media Files | *.mp4 *.mkv *.mov *.m4v *.qt *.webm *.mp3 *.wav *.flac *.m4a",
            ]
        else:
            cmd = ["zenity", "--file-selection", "--directory", "--title=Select Folder - VideOn"]
        if start_dir:
            cmd.append(f"--filename={start_dir}/")
    elif backend == "kdialog":
        target = start_dir or str(Path.home())
        if mode == "files":
            cmd = [
                "kdialog",
                "--getopenfilename",
                "--multiple",
                "--separate-output",
                target,
                "*.mp4 *.mkv *.mov *.m4v *.qt *.webm *.mp3 *.wav *.flac *.m4a",
            ]
        else:
            cmd = ["kdialog", "--getexistingdirectory", target]
    elif backend == "osascript":
        if mode == "files":
            script = (
                "set chosen to choose file with multiple selections allowed\n"
                "set out to {}\n"
                "repeat with f in chosen\n"
                "  set end of out to POSIX path of f\n"
                "end repeat\n"
                "set AppleScript's text item delimiters to linefeed\n"
                "return out as text"
            )
        else:
            script = "return POSIX path of (choose folder)"
        cmd = ["osascript", "-e", script]
    else:
        if mode == "files":
            tk_code = (
                "import tkinter as tk\n"
                "from tkinter import filedialog\n"
                "r = tk.Tk(); r.withdraw()\n"
                "paths = filedialog.askopenfilenames("
                f"initialdir={start_dir!r} or None, "
                "filetypes=[('Media', '*.mp4 *.mkv *.mov *.m4v *.qt *.webm *.mp3 *.wav *.flac *.m4a')])\n"
                "print('\\n'.join(paths))\n"
            )
        else:
            tk_code = (
                "import tkinter as tk\n"
                "from tkinter import filedialog\n"
                "r = tk.Tk(); r.withdraw()\n"
                f"p = filedialog.askdirectory(initialdir={start_dir!r} or None)\n"
                "print(p or '')\n"
            )
        cmd = [sys.executable, "-c", tk_code]

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=180.0)
    except TimeoutError:
        return {
            "available": True,
            "cancelled": True,
            "paths": [],
            "backend": backend,
            "detail": "Dialog timed out.",
        }
    except OSError as exc:
        return {
            "available": False,
            "cancelled": True,
            "paths": [],
            "backend": backend,
            "detail": str(exc),
        }

    if proc.returncode != 0:
        return {
            "available": True,
            "cancelled": True,
            "paths": [],
            "backend": backend,
            "detail": stderr.decode("utf-8", errors="ignore").strip() or None,
        }

    raw_out = stdout.decode("utf-8", errors="ignore")
    paths = [line.strip() for line in raw_out.splitlines() if line.strip()]
    return {
        "available": True,
        "cancelled": len(paths) == 0,
        "paths": paths,
        "backend": backend,
        "detail": None,
    }


def _render_browse_placeholder(out_path: Path, *, is_audio: bool, ext: str) -> None:
    img = Image.new("RGB", (320, 180), color=(9, 12, 18))
    draw = ImageDraw.Draw(img)
    if is_audio:
        bars = [18, 42, 68, 30, 84, 54, 92, 46, 72, 34, 60, 26]
        start_x = 64
        for idx, h in enumerate(bars):
            x = start_x + idx * 16
            draw.rectangle([x, 90 - h // 2, x + 8, 90 + h // 2], fill=(34, 211, 238))
        draw.text((16, 150), f"AUDIO · {ext.upper()}", fill=(148, 163, 184))
    else:
        draw.rectangle([20, 20, 300, 160], outline=(245, 158, 11), width=2)
        draw.polygon([(142, 66), (142, 114), (186, 90)], fill=(245, 158, 11))
        draw.text((16, 150), f"VIDEO · {ext.upper()}", fill=(148, 163, 184))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="JPEG", quality=82)


async def ensure_browse_thumbnail(
    file_path: Path,
    *,
    scratch_dir: Path,
    runner: MediaRunner,
) -> Path:
    """Return a cached 320px JPEG thumbnail for a local video or audio file."""
    resolved = validate_local_browsable_media_file(file_path)
    st = resolved.stat()
    cache_dir = (scratch_dir / "browse_thumbs").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(f"{resolved}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()[:24]
    out_path = cache_dir / f"{digest}.jpg"
    if out_path.is_file() and out_path.stat().st_size > 0:
        return out_path

    ext = resolved.suffix.lstrip(".").lower()
    if resolved.suffix.lower() in AUDIO_EXTS:
        _render_browse_placeholder(out_path, is_audio=True, ext=ext)
        return out_path

    async with _BROWSE_THUMB_SEM:
        if out_path.is_file() and out_path.stat().st_size > 0:
            return out_path
        if runner.capabilities().ffmpeg_available:
            for seek_s in ("1.0", "0.0"):
                args = [
                    "-y",
                    "-ss",
                    seek_s,
                    "-i",
                    str(resolved),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=320:-2",
                    "-q:v",
                    "5",
                    str(out_path),
                ]
                try:
                    await runner.run_ffmpeg(args, timeout_sec=15.0)
                except Exception:  # noqa: BLE001
                    pass
                if out_path.is_file() and out_path.stat().st_size > 0:
                    return out_path
        _render_browse_placeholder(out_path, is_audio=False, ext=ext)
        return out_path
