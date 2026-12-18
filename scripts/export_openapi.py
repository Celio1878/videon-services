"""Export FastAPI OpenAPI schema to openapi.json and verify zero drift with --check."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check", action="store_true", help="Verify committed openapi.json matches current FastAPI app."
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cfg = Settings(
            data_dir=tmp_path / "data",
            media_roots=[tmp_path / "recordings"],
            scratch_dir=tmp_path / "scratch",
            export_dir=tmp_path / "exports",
            hf_home=tmp_path / "hf_cache",
        )
        app = create_app(cfg)
        schema = json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n"

    out_path = ROOT / "openapi.json"
    if args.check:
        if not out_path.exists():
            print("FAIL: openapi.json does not exist.", file=sys.stderr)
            return 1
        current = out_path.read_text(encoding="utf-8")
        if current != schema:
            print("FAIL: openapi.json is out of date. Run `uv run python scripts/export_openapi.py`.", file=sys.stderr)
            return 1
        print("OK: openapi.json matches FastAPI schema.")
        return 0

    out_path.write_text(schema, encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
