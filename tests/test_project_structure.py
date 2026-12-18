"""Automated project structure, license hygiene, AST safety, and Aldeon umbrella checks."""

from __future__ import annotations

from scripts.validate_structure import SERVICE_ROOT, validate_ecosystem, validate_service


def test_videon_service_structure_and_license_hygiene() -> None:
    errors = validate_service()
    assert errors == [], f"Service structure errors: {errors}"


def test_videon_aldeon_ecosystem_boundaries_when_present() -> None:
    aldeon_root = SERVICE_ROOT.parent.parent
    if not (aldeon_root / "AGENTS.md").exists():
        return
    eco_errors = validate_ecosystem()
    assert eco_errors == [], f"Ecosystem boundary errors: {eco_errors}"
