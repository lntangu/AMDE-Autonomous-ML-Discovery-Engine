"""Enable `python -m amde_actn` invocation matching the `amde-actn` console script."""

from __future__ import annotations

from amde_actn.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
