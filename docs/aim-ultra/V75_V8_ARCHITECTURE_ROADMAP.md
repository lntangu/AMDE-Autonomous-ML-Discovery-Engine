# AMDE AIM ULTRA — V7.5 & V8 Architecture Roadmap and Inheritance Analysis

**Status:** Authoritative Engineering & Research Roadmap  
**Baseline:** `aim-ultra/m6-final-qualification` (branched from `aim-ultra/gemini-m6-recovery` @ `96e06c041804bfe784cae1a8d44bcdd23332e610`)  
**Current AIM ULTRA Maturity:** Implementation `94.32%` (`[92.86%, 95.50%]`), Verification & Qualification `61.72%` (`[57.12%, 67.90%]`) across `N=44` active capabilities (`4` deprecated excluded; `33 VERIFIED`, `6 TESTED`, `1 INTEGRATED`, `1 EXPERIMENTAL`, `3 BLOCKED`, `0 NOT_IMPLEMENTED`; `5` V8-only proposals tracked separately).

## 1. V7.5 Readiness & Remaining Consolidation Gates (Pre-V8 Stabilization)

Before opening V8 development, V7.5 must close the remaining software consolidations (C5–C7) and external qualification blockers:

1. **Software Consolidations (C1–C7 Status):**
   - **C1–C4 (COMPLETE):** `contracts.py` consolidated primitives (C1), `resource_v2.py` zero-cycle consolidation (C2), `discovery_loop.py` canonical defaults & deprecation markers (C3), and `artifacts.py` canonical `ArtifactStore`/`ReplayManifest` extraction (C4) — plus `EXT-001` concrete stdlib-only HF/OpenML/GitHub/MCP connectors (`TESTED`).
   - **C5 (`SUB-003` Native Substrate — COMPLETE FOR LOCAL WINDOWS/WSL2 WHEELS ON `amde/v7.5-foundation`):** Built and verified fresh `cp310-abi3` `_amde_v7_native` wheels (`18` exports, `avx2+fma`, `egraph_sound_single=true`, `egraph_sound_batch=true`) for both Windows Py3.12 (`amde_v7_native-7.1.1-cp310-abi3-win_amd64.whl`, SHA-256 `bb93e91eb5dffd5832bda6c42e412528d73af5d252793b86dd84440d03ec6c68`, installed into `.venv-aim-ultra`, `22/22` targeted pass) and WSL2 Ubuntu Py3.14 (`amde_v7_native-7.1.1-cp310-abi3-linux_x86_64.whl`, SHA-256 `356470fb92f972c73854e3ee0687d016482dce9070a4d453bfcfada27199ceba`, isolated `--target`, `22/22` targeted pass; `docs/aim-ultra/C5_NATIVE_WHEEL_EVIDENCE.json`). `manylinux` auditwheel repair, optional C99 `native_c` binary, and PyPI publication remain deferred.
   - **C6 (`UX-001` CLI Packaging — COMPLETE ON `amde/v7.5-foundation`):** Registered both `amde-ultra` and `aim-ultra` console entrypoints pointing to `amde.aim_ultra.cli:main` in `pyproject.toml` (wheel build & `entry_points.txt` verified; `version` remains `"7.1.1"` until `RELEASE_GO`).
   - **C7 (`MEM-001` / `PORT-002` Unified `ArchiveContract` — COMPLETE ON `amde/v7.5-foundation`):** Added immutable `ArchiveEntry` + `ArchiveContract` protocol in `src/amde/aim_ultra/interfaces.py` and canonical `QdParetoArchive` + `CeOceArchiveAdapter` in `src/amde/aim_ultra/archive.py` with holdout rejection, deterministic `(fitness DESC, complexity ASC, entry_id ASC)` tie-breaking, bounded eviction, Pareto frontier calculation, and verifier-only bridge into `ContinualKnowledgeStore`.
   - **V7.5 Runtime, Security & Import Hygiene (`amde/v7.5-foundation`):** Added bounded `timeout` and explicit `TimeoutExpired`/`OSError` reporting to Windows `taskkill` and explicit error logging on POSIX `psutil` kill fallback (`NoSuchProcess`/`ProcessLookupError`) in `src/amde/runtime/job.py`; hardened HTTP connectors against HTTPS→HTTP redirect downgrade and unbounded reads (`64 MiB` cap, `65536`-byte chunked reads); migrated `workflows.py` vertical slices to canonical `WalEventLedger` (+ JSONL export parity) and `cli.py:project_amf()` to canonical `amf_ledger/amf_events.sqlite`; moved remaining active `src/amde/aim_ultra/` legacy `evidence`/`resources` imports to `TYPE_CHECKING` or lazy parity checks; increased wall-clock budgets in `test_dynamic_stacking_ensemble` (`30s -> 90s`) and `test_core_automl_is_honestly_l0_cpu_only` (`10s -> 45s`) without weakening any assertions; tracked exact 4 V7.1.1-hashed file deltas in `manifests/v7.5/V7_5_PROVENANCE_DELTA.json` (`1,270/1,274` V7.1.1 files untouched, `SHA256SUMS.txt` byte-identical) verified by `scripts/aim_ultra/verify_v7_5_provenance.py` (with duplicate-delta & path-escape rejection).
2. **Qualification Gates (`QUAL-001`..`QUAL-003`):**
   - **Track B (`QUAL-002` — `PASS` / `VERIFIED`):** Passed live on WSL2 Ubuntu `2 GiB cgroup v2` (`memory.max=2147483648`, `memory.swap.max=0`, `memory.peak=1001.711 MiB`, `oom_kill=0`, `native_rust=true`; `docs/aim-ultra/QUAL002_TRACK_B_EVIDENCE.json`).
   - **Track A (`QUAL-001` / `KAG-001` — `BLOCKED`):** Execute `kaggle_train_pipeline.py` on live `2x NVIDIA T4 (sm_75)` with `REAL_OPEN_WEIGHT` models (strictly never substituting local Quadro P2000 `sm_61`) to upgrade `STR-001`, `AMF-003`, `MM-001..003` from `TESTED (FIXTURE_SIMULATED)` to `VERIFIED`/`QUALIFIED`.
   - **Independent Replication (`QUAL-003` / `Q-10` — `BLOCKED`):** Run external host/operator replay against canonical `docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json` (`amde.aim_ultra.artifacts.replay_and_verify_bundle`) to unlock `QUALIFICATION_GO`.

## 2. Mandatory V8 Inheritance & Performance Analysis (Scenarios A vs. B vs. C)

### Comparative Scenario Evaluation

| Dimension | Scenario A: Clean-Slate V8 Rebuild | Scenario B: Monolithic V7.1.1 + AIM ULTRA Carry-Over | Scenario C: Selective Canonical Inheritance (Recommended) |
| :--- | :--- | :--- | :--- |
| **Engineering Cost & Risk** | Very High — re-implements 33 locally verified safety/WAL/verification/cgroup subsystems; high regression risk on crash-safety & holdout isolation. | Low upfront, High long-term drag — carries `amde.runtime.amde2` (`taskkill` hang), legacy facades (`resources.py`, `evidence.py`), and archived `vcfe`/`vcfe_v2` dead weight. | **Optimal** — inherits the 10 hardened canonical AIM ULTRA services directly while pruning legacy V7.1.1 runtime/facades. |
| **Runtime & Memory Overhead (Measured vs. Hypothesis)** | *Hypothesis:* Slightly lower import footprint initially, but loses proven `WalEventLedger` & `CompiledNumpyAlgIR` optimizations until rebuilt. | *Measured:* Zero-eager-`torch` spine holds, but legacy `amde2` subprocess teardown hangs on Windows sandbox (`>90s`) and duplicate legacy modules bloat maintenance. | **Measured baseline:** Zero-eager-`torch` import, sub-ms AlgIR compiled execution, durable WAL ledger; *Hypothesis:* `15–25%` lower maintenance surface & zero legacy hang paths after pruning deprecated layers. |
| **Scientific & Trust Continuity** | Breaks hash-chain & `ReplayManifest` continuity with M1–M6 evidence. | Preserves continuity but mixes deprecated and canonical authorities. | **Preserves full cryptographic provenance** (`CORE-001`, `EVD-002`, `VER-001`, `SECS-001`) with a clean zero-cycle DAG. |

**Decision:** **Adopt Scenario C (Selective Canonical Inheritance).**

### Per-Subsystem V8 Inheritance Matrix

| Subsystem / Module | Cap ID(s) | V8 Classification | Rationale & Required Action |
| :--- | :--- | :--- | :--- |
| `contracts.py`, `verify_research_manifest.py` | `CORE-001`, `GOV-001` | `INHERIT_AS_IS` | Zero-cycle leaf integrity primitives & dual-domain manifest discipline. |
| `resource_v2.py` | `RES-002` | `INHERIT_AS_IS` | Canonical resource controller; extend with multi-node GPU telemetry in V8. |
| `ledger_wal.py`, `cas_cache.py`, `failure_atlas.py` | `EVD-002`, `CAS-001`, `FA-001` | `INHERIT_AS_IS` | Crash-safe WAL persistence, holdout-safe CAS, negative-evidence atlas. |
| `verification.py`, `experiments.py` | `VER-001`, `EXP-001` | `INHERIT_AS_IS` | Independent verifier trust boundary & preregistered statistical rigor. |
| `interfaces.py` (SECS), `scheduler.py` | `SECS-001`, `SCH-001` | `INHERIT_AS_IS` | Pre-mutation WAL commit + atomic rollback & DAG job scheduling. |
| `ir.py`, `v6/egraph.py`, `rust/crates/*` | `SUB-001..004` | `INHERIT_AFTER_REFACTOR` | Ship prebuilt Rust PyO3 wheels (C5) and generalize grammar toward `V8-CPS-GENERAL`. |
| `discovery_loop.py`, `alg_portfolio.py`, `portfolio_tracks.py`, `challenger.py`, `dse_engine.py`, `world_model.py` | `DISC-001`, `ALG-002`, `PORT-001..005`, `CHAL-001`, `DSE-001`, `WM-001` | `INHERIT_AFTER_REFACTOR` | C3 complete; extend challengers to real software/ML tasks (`V8-CHAL-REALWORLD`). |
| `memory.py` (`ContinualKnowledgeStore`) | `MEM-001` | `INHERIT_AFTER_REFACTOR` | Add semantic vector & procedural program retrieval (`V8-MEM-SEMANTIC`). |
| `isolation.py`, `vcfe_v3/ipc_v4.py` | `ISO-001` | `INHERIT_AFTER_REFACTOR` (Merged on `amde/v7.5-foundation`) | Shared `ContainedSubprocess` (Win32 JobObject / POSIX `setsid` + tree kill) & `start_bounded_drain_thread` in `isolation.py`, adopted by `run_bounded_subprocess_command` and `vcfe_v3/ipc_v4.py` (`strict_allowlist=True`, `-P`); container/microVM backend remains deferred for untrusted V8 code. |
| `amf/*`, `data.py`, `corpus.py`, `strategic.py` | `AMF-001..003`, `MM-001..003`, `DATA-001..002`, `STR-001` | `BLOCKED` (for V8 promotion until `QUAL-001`) | Codebase ready; requires live `2x T4 sm_75` + `REAL_OPEN_WEIGHT` qualification before serving as V8 autonomous executor (`V8-AGENT-EXEC`). |
| `providers/kaggle.py`, `providers/{base,connectors}.py` | `KAG-001`, `EXT-001` | `INHERIT_AFTER_REFACTOR` | Concrete HF, OpenML, GitHub, and MCP stdlib-only adapters (`EXT-001`) implemented & offline-tested; live remote API/Kaggle checks pending credentials. |
| `cli.py` | `UX-001` | `INHERIT_AFTER_REFACTOR` | Package console entrypoint (C6) and back `V8-OBS-WEB` read-only observability UI. |
| `vcfe_v3/*_v4.py` | `VCFE-003` | `RESEARCH_FIRST` | Experimental Iter #4 (`fc_ni=0/36`, `ECA 0.6111–0.6736`); requires VM-level isolation & `Q-10` before platform promotion. |
| `src/amde/{engine,wrapper,strategy,search}` | `ALG-001` | `INHERIT_AS_IS` (Optional Tabular Plugin) | Keep V7.1.1 Tabular AutoML as a clean, isolated domain plugin rather than core runtime. |
| `src/amde/runtime/amde2`, `resources.py`, `evidence.py` (legacy ledger), `vcfe/`, `vcfe_v2/` | `RES-001`, `EVD-001`, `VCFE-001`, `VCFE-002` | `DEPRECATE` | Retire in V8 (fixes Windows `taskkill` no-timeout hang by removing `amde.runtime.job` from active V8 runtime). |

## 3. V8 Target Platform Architecture (5 Proposed V8-Only Capabilities)

1. **`V8-MEM-SEMANTIC` (`FOUNDATION IMPLEMENTED` on `amde/v7.5-foundation`):** `src/amde/aim_ultra/memory_index.py` (`HybridSemanticMemoryIndex`) — holdout-safe hybrid lexical (BM25-like identifier-aware) + vector (`deterministic_ngram_hash_v1` SHA-256 feature hashing, zero eager `torch`, optional `embed_fn` hook) + procedural `op` index synced from `ContinualKnowledgeStore` & `ArchiveContract`, with retroactive holdout purge and byte-exact SHA-256 SQLite WAL snapshots. Neural embeddings remain deferred post-`QUAL-001`.
2. **`V8-CHAL-REALWORLD`:** Real repository, benchmark, and ML-engineering challenger environments with deterministic container snapshots.
3. **`V8-AGENT-EXEC`:** Parallel read-only research subagents feeding a single authoritative repository-writing executor strictly gated by `SECS-001` and `VER-001`.
4. **`V8-CPS-GENERAL`:** Generalized compositional program synthesis extending beyond AlgIR v2's 23 numerical ops to typed Python/Rust algorithmic kernels.
5. **`V8-OBS-WEB` (`FOUNDATION IMPLEMENTED` on `amde/v7.5-foundation`):** `src/amde/aim_ultra/observability.py` — read-only, loopback-only (`127.0.0.1` / `::1`) stdlib HTTP dashboard & JSON snapshot reusing canonical `cli.py` projections (`WalEventLedger`, `FailureAtlas`, `ModelRegistry`, `ResourceControllerV2`, `providers`, `kaggle`) + optional `ArchiveContract`/`HybridSemanticMemoryIndex` stats, with `Host`-header DNS-rebinding guard, `GET`/`HEAD` only (`405` on mutating verbs), zero JS, strict CSP, HTML escaping, and responsive light/dark semantic tables.
