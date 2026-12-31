"""Enable `python -m amde_v8` by delegating directly to `amde_v8.cli:main`."""

from __future__ import annotations

from amde_v8.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
