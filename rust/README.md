# `rust/` — Native Rust Workspaces

| Path | Role | Status |
|---|---|---|
| `rust/amde_v75_core/` | Active `#![forbid(unsafe_code)]` PyO3 exact-fp64 foundation core (`0` advisories under `cargo-audit 0.23.0`) | Tested in `v8-unified-platform.yml`; **not shipped** in pure-Python `v8.0.0`/`v8.0.1` wheels (`abi3` platform wheels planned for `V8.1.0`) |
| `rust/Cargo.lock`, `rust/crates/` | Preserved legacy V7.1.1 ACR Rust crates (`amde-v7-native`) | Historical/compatibility; emits `RUSTSEC-2024-0436` unmaintained warning on `paste 1.0.15` (not shipped in V8 wheels) |
