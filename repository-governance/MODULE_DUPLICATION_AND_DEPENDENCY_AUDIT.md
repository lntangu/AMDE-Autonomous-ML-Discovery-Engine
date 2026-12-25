# Module Duplication & Dependency Audit

| Area | Primary (`src/amde/`) | Unified V7.5/V8 (`src/amde_v75/`, `src/amde_v8/`) | Resolution |
|---|---|---|---|
| Package & Rust | `amde-automl` `7.1.1`, `rust/crates/*` | `rust/amde_v75_core` (`abi3`) | Coexist with zero collision; single root `pyproject.toml` |
| CLI | `amde`, `amde-v6`, `amde-v7`, `amde-ultra`, `aim-ultra` | `amde-v75`, `amde-v8` | Kept `amde` bound to `amde.cli:main` for backward compatibility |
| Research / World Model | `src/amde/aim_ultra/` (AIM ULTRA GA `8122a335`, VCFE v1-v3) | `src/amde_v8/{world_model,voi,scientific,evolution}.py` | Both retained with distinct module namespaces; zero blind deletion |
| Dependencies | Existing heavy `[project.dependencies]` retained for `amde-automl` compat | Optional extras `v75`, `v8`, `v8-classic`, `v8-aim`, `v8-full`; lazy imports | Base `amde_v75`/`amde_v8` imports remain zero-heavy-ML |
