# AMDE 7.1.1 Security & Trust Boundary Audit (Deliverable 13)

**Version:** `7.1.1`
**Branch:** `stabilization/amde-v7.1.1`
**Audit Scope:** Deserialization (`pickle`/`joblib`/`yaml`/`np.load`/`eval`/`exec`), Subprocess Execution (`shell=False`), Path Traversal & Atomic Persistence, EventLedger Integrity, Provenance Determinism, and Supply-Chain / Compiler Hygiene.

---

## 1. Deserialization & Dynamic Code Execution Boundaries

| Surface / File | Mechanism | Verification & Trust Boundary |
|---|---|---|
| `src/amde/wrapper.py:1329-1336, 1897-1904` | `AMDEClassifier` / `AMDERegressor` `__getstate__` / `__setstate__` (`pickle` / `joblib`) | Drops unpicklable `engine_` handle. **Trust Boundary:** Loading `.pkl`/`.joblib` files executes arbitrary pickle opcodes and is strictly restricted to **trusted local artifacts** (never untrusted uploads/network payloads). Callers should verify SHA-256 digests (`ArtifactStore.read_bytes(..., sha256=...)` or `compute_sha256_file`) prior to `pickle.load`/`joblib.load`. |
| `src/amde/evaluation/isolation.py`, `arena/runners/subprocess_runner.py`, `v6/sandbox.py`, `v6/planner.py` | `multiprocessing.get_context("spawn")` `Pipe` | Local parent-to-spawned-worker IPC only; never exposed to external network inputs. |
| `src/amde/arena/datasets/staging.py:135` | `np.load(npz_path, allow_pickle=False)` | Explicitly disables NumPy object-pickle loading. |
| `src/amde/arena/config.py:31` | `yaml.safe_load(text)` | Uses `safe_load`; zero unsafe `yaml.load` calls. |
| `src/amde/**` & `benchmarks/OMEGA/v3.1/run_omega_v3_1.py` | `eval` / `exec` / AST scan | `scripts/audit/custom_ast_security_scan.py` & static inspection confirm **0 live `eval()`/`exec()` calls**, **0 `pickle.loads` on untrusted data**, **0 disabled TLS checks**, **0 `tempfile.mktemp`**. (4 `amde2.py` `script_token` hits are verified false positives for `"research_campaign.py"` filenames.) |

---

## 2. Subprocess & Command Execution (`shell=False`)

Every `subprocess.run` and `subprocess.Popen` across `src/amde/` and `benchmarks/OMEGA/v3.1/run_omega_v3_1.py` uses **list-form argv with `shell=False`** and explicit timeouts:
- `src/amde/runtime/provenance.py`: `["git", ...]` with `cwd=str(probe_cwd)` and `timeout=10`.
- `src/amde/runtime/resources.py`: `["nvidia-smi", ...]` and `[sys.executable, "-c", script]` with explicit `timeout`.
- `src/amde/runtime/supervisor.py`, `job.py`, `amde2.py`: `["taskkill", "/PID", str(pid), "/T", "/F"]` and `Popen(cmd_list, ...)` with explicit `creationflags` on Windows.
- `src/amde/hardware/profile.py` & `src/amde/v6/hardware.py`: `[nvsmi, "--query-gpu=...", ...]` with `timeout=1.5`.
- `src/amde/arena/runners/container_runner.py`: Hardened Docker invocation (`--read-only --cap-drop=ALL --security-opt=no-new-privileges --network=none`).
- `src/amde/arena/championships/novelty.py`: `[sys.executable, "-c", script]` passing JSON via `stdin` (`timeout=60`).

---

## 3. Path Traversal, Symlink & Atomic Persistence Hardening (M4)

- **`ArtifactStore` (`src/amde/storage/artifacts.py`):**
  - `_resolve_contained_path()` rejects empty paths, NUL bytes, absolute paths, `..` traversal, symlinks, store-root `"."` references, and paths escaping `self.root.resolve()`.
  - `_validate_extension()` (`_SAFE_EXTENSION_RE`) prevents directory traversal via extension strings.
  - `_total_bytes()` skips symlinks; `read_bytes(relative_path, sha256=...)` & `verify_stored_artifacts()` enforce SHA-256 integrity.
- **`CheckpointManager` (`src/amde/storage/checkpoint.py`):** Refuses symlink `latest.json` overwrite in `save()`, skips symlinks in `load()` / `list_checksums()`, and uses deterministic `st_mtime_ns` + filename backup recovery.
- **`Ledger` (`src/amde/storage/ledger.py`):** Escapes `%`, `_`, `\` SQL `LIKE` wildcards (`ESCAPE '\'`) in `find_candidates()` and wraps metadata/event/resource writes in `with self.transaction()`.
- **`EventLedger` (`src/amde/ledger/event_ledger.py`):** Atomic `export_jsonl()` and `export_audit_bundle()` (`audit_anchor.json`) via same-directory temp file + `flush()` + `safe_fsync()` + `robust_replace()`; bounded `_seen_event_map` (`OrderedDict` capped at `4096` entries); hardened `verify_jsonl_chain()` / `verify_audit_bundle()` returning `(False, reason)` cleanly on malformed JSONL/non-mapping records.
- **`provenance.py` (`src/amde/runtime/provenance.py`):** `compute_array_sha256()` hashes canonicalized values (`_canonicalize_element`) for `dtype=object` and pandas DataFrames/Series instead of raw `PyObject*` pointer bytes; `generate_provenance_manifest()` writes atomically via `atomic_write_text()`.
- **Existing Containment Guards (`util.py`, `config.py`, `arena/artifacts/verifier.py`, `amde2.py`):** Enforced `relative_to()`, symlink rejection, and zip-slip member validation.

---

## 4. Supply-Chain, Compiler Flags & Dependency Hygiene

- **Zero Non-Portable CPU Flags:** Verified across `setup.py`, `pyproject.toml`, `rust/`, and `src/` that zero `-march=native` or `-C target-cpu=native` flags exist in build scripts.
- **License Consistency:** Root `pyproject.toml` (`MIT`), `rust/Cargo.toml` (`MIT`), `rust/crates/amde_py/pyproject.toml` (`MIT`), and `CITATION.cff` (`MIT`) are aligned.
- **Static Web PWA (`web/_headers`):** Enforces `Content-Security-Policy` (`script-src 'self'; style-src 'self'; object-src 'none'`), `X-Frame-Options: DENY`, zero inline `style=` attributes, and zero local `/home/` or `/mnt/` path leaks (verified by `scripts/v6/verify_web_pwa.py`).
