# Contributing to VideOn Services

1. Fork and branch from `develop`.
2. Use Conventional Commits (`feat(videon-services): ...`, `fix(videon-services): ...`).
3. Ensure all dependencies remain strictly Apache-2.0, MIT, BSD, or PSF compatible (never add GPL-3.0 or Non-Commercial packages/weights).
4. Run all local gates before opening a PR:
   ```bash
   uv run ruff check .
   uv run ruff format --check .
   uv run mypy app
   uv run pytest -m "not gpu"
   uv run python scripts/export_openapi.py --check
   uv run python scripts/validate_structure.py
   ```
