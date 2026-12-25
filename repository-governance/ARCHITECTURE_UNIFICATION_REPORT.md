# Architecture Unification Report

See canonical architecture doc: [`../docs/architecture/UNIFIED_PLATFORM_ARCHITECTURE.md`](../docs/architecture/UNIFIED_PLATFORM_ARCHITECTURE.md).

- One repository, one version authority (`amde-automl` `7.1.1`), three profiles (`classic`, `aim`, `full`), zero package/crate collisions (`rust/crates/*` vs `rust/amde_v75_core/`).
- `WalEventLedger` and `ResourceControllerV2` remain canonical with truthful `memory_limit_enforced: false` on unprivileged hosts (`require_hard_limit=True` fails closed).
- `src/amde_v75` and `src/amde_v8` maintain zero eager heavy ML imports.
