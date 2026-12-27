"""Context-aware project structure validator for VideOn (standalone service + optional Aldeon --ecosystem)."""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_SERVICE_FILES = [
    "ARCHITECTURE.md",
    "LICENSE",
    "NOTICE",
    "README.md",
    "CONTRIBUTING.md",
    "CODE_OF_CONDUCT.md",
    "SECURITY.md",
    "pyproject.toml",
    "uv.lock",
    "openapi.json",
    "Dockerfile",
    "docker-compose.yml",
    "alembic.ini",
    "alembic/env.py",
    "alembic/versions/0001_initial_schema.py",
    ".env.example",
    ".gitignore",
    ".gitleaks.toml",
    ".python-version",
    "infra/terraform/versions.tf",
    "infra/terraform/variables.tf",
    "infra/terraform/main.tf",
    ".github/workflows/ci.yml",
    ".github/workflows/gitleaks.yml",
    ".github/workflows/terraform.yml",
    ".github/dependabot.yml",
    "app/main.py",
    "app/cli/main.py",
    "app/core/config.py",
    "app/core/db.py",
    "app/core/security.py",
    "app/core/middleware.py",
    "app/models/schema.py",
    "app/ingest/sync.py",
    "app/ingest/proxy.py",
    "app/jobs/vram.py",
    "app/jobs/queue.py",
    "app/recipes/registry.py",
    "app/recipes/director.py",
    "app/render/compiler.py",
    "app/export/nle.py",
    "app/extras/enhancers.py",
    "scripts/export_openapi.py",
    "scripts/validate_structure.py",
]

FORBIDDEN_LICENSE_PACKAGES = ("robust-video-matting", "rvm", "rmbg", "bria-rmbg", "python-mlt")


ALLOWED_CLASS_BASES = {
    "SQLModel",
    "BaseModel",
    "BaseSettings",
    "Protocol",
    "TypedDict",
    "NamedTuple",
    "Exception",
    "RuntimeError",
}


def _class_base_names(node: ast.ClassDef) -> set[str]:
    names: set[str] = set()
    for base in node.bases:
        if isinstance(base, ast.Name):
            names.add(base.id)
        elif isinstance(base, ast.Attribute):
            names.add(base.attr)
    return names


def _is_dataclass_decorated(node: ast.ClassDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id in ("dataclass", "_dc"):
            return True
        if isinstance(dec, ast.Call):
            if isinstance(dec.func, ast.Name) and dec.func.id in ("dataclass", "_dc"):
                return True
            if isinstance(dec.func, ast.Attribute) and dec.func.attr == "dataclass":
                return True
    return False


def _validate_functions_over_classes(errors: list[str]) -> None:
    """Enforce zero behavior classes across app/ and tests/ (allow schemas, exceptions, Protocols, dataclasses)."""
    for sub in ("app", "tests"):
        target_dir = SERVICE_ROOT / sub
        if not target_dir.exists():
            continue
        for py_file in sorted(target_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            rel = py_file.relative_to(SERVICE_ROOT)
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue
                bases = _class_base_names(node)
                is_dc = _is_dataclass_decorated(node)
                if not is_dc and not (bases & ALLOWED_CLASS_BASES):
                    errors.append(
                        f"Disallowed class {rel}:{node.lineno} class {node.name} — "
                        "use functions/closure factories instead of classes."
                    )
                    continue
                methods = [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                if methods and "Protocol" not in bases and "BaseSettings" not in bases:
                    errors.append(
                        f"Class with behavior methods {rel}:{node.lineno} class {node.name} ({', '.join(methods)}) — "
                        "move behavior to module functions or closure factories."
                    )


def validate_service() -> list[str]:
    errors: list[str] = []
    for rel in REQUIRED_SERVICE_FILES:
        if not (SERVICE_ROOT / rel).exists():
            errors.append(f"Missing required service file: {rel}")

    lic = (SERVICE_ROOT / "LICENSE").read_text(encoding="utf-8", errors="ignore")
    if "Apache License" not in lic:
        errors.append("LICENSE must be Apache-2.0")

    pyproject = (SERVICE_ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
    for banned in FORBIDDEN_LICENSE_PACKAGES:
        if re.search(rf'["\']{re.escape(banned)}["\'\s>=<]', pyproject):
            errors.append(f"Forbidden GPL/NC dependency detected in pyproject.toml: {banned}")

    gitignore = (SERVICE_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pat in (".env", "*.db", "data/", ".venv/", ".terraform/"):
        if pat not in gitignore:
            errors.append(f".gitignore missing required deny pattern: {pat}")

    # AST audit: zero shell=True anywhere in app/
    for py_file in (SERVICE_ROOT / "app").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        errors.append(f"Forbidden shell=True subprocess call in {py_file.relative_to(SERVICE_ROOT)}")
    _validate_functions_over_classes(errors)
    return errors


def validate_ecosystem() -> list[str]:
    errors: list[str] = []
    videon_dir = SERVICE_ROOT.parent
    aldeon_root = videon_dir.parent

    if (videon_dir / "mobile").exists():
        errors.append("aldeon/videon/mobile/ must NOT exist (Desktop + Web only)")

    mem_path = videon_dir / "MEMORY.md"
    if not mem_path.exists():
        errors.append("Missing aldeon/videon/MEMORY.md")
    elif mem_path.stat().st_size >= 20_000:
        errors.append(f"MEMORY.md exceeds 20KB ceiling ({mem_path.stat().st_size} bytes)")

    for doc in ("ARCHITECTURE.md", "SECURITY.md", "RELIABILITY.md", "API.md"):
        if not (aldeon_root / "docs" / "videon" / doc).exists():
            errors.append(f"Missing aldeon/docs/videon/{doc}")

    agents_txt = (aldeon_root / "AGENTS.md").read_text(encoding="utf-8")
    if "VideOn" not in agents_txt or "/videon" not in agents_txt:
        errors.append("aldeon/AGENTS.md must register VideOn and /videon")

    app_root = aldeon_root / "app"
    if app_root.exists():
        vercel_txt = (app_root / "vercel.json").read_text(encoding="utf-8")
        if "videon.aldeon.app" not in vercel_txt:
            errors.append("aldeon/app/vercel.json missing videon.aldeon.app redirect")
        routes_txt = (app_root / "src" / "routes.ts").read_text(encoding="utf-8")
        if "routes/videon/VideOnLandingPage.tsx" not in routes_txt:
            errors.append("aldeon/app/src/routes.ts missing VideOn routes")
        videon_routes_dir = app_root / "src" / "routes" / "videon"
        if videon_routes_dir.exists():
            for f in videon_routes_dir.rglob("api.*"):
                errors.append(f"Zero-backend violation: found {f}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ecosystem", action="store_true", help="Also validate Aldeon umbrella layout & web parity.")
    args = parser.parse_args()

    errors = validate_service()
    if args.ecosystem:
        errors.extend(validate_ecosystem())

    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1
    print("OK: VideOn project structure validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
