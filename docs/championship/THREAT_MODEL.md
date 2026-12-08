# AMDE Championship Arena — Security & Scientific Threat Model

| Threat Vector | Mitigation Implemented in AMDE Championship Arena |
|---|---|
| **Arbitrary Code Execution via PRs** | `.github/workflows/arena-*.yml` run schema, manifest, config validation, and unit tests over vetted repository fixtures only — untrusted external code is never executed on GitHub-hosted PR runners. |
| **Test-Set / OOD Leakage** | `build_disjoint_split` + `audit_split_leakage` check exact index overlap, duplicate feature hashes (`compute_duplicate_groups`), group crossover, and forward temporal ordering before fit. Discovery `SealedOODSuite` is single-use token-gated post-search. |
| **Secret Exfiltration & Network Egress** | `scrub_environment` strips tokens/keys (`GITHUB_TOKEN`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, AWS/GCP keys) in isolated subprocesses; Docker runner template enforces `--network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges --pids-limit=64 --memory=...`. |
| **NaN / Infinity JSON Poisoning** | All serializers route through `sanitize_rfc8259` and `safe_json_dumps(..., allow_nan=False)` so browser `Response.json()` and strict JSON parsers fail closed on invalid floats. |
| **Forged Officiality / Result Tampering** | `write_immutable_run_bundle` refuses overwrites (`ImmutabilityViolationError`) and computes canonical SHA-256 digests (`SHA256SUMS.txt` + `result_hash`). `build_arena_leaderboard` rejects any bundle failing `verify_run_bundle` or outside `results/arena/official/` with `officiality != OFFICIAL_SANDBOXED`. |
| **Browser XSS / CSP Bypass** | Web UI enforces strict CSP (`default-src 'self'; script-src 'self'; style-src 'self'`) with zero inline styles, zero inline scripts, and strictly DOM `textContent` construction. |
| **False Novelty Claims** | 4-layer pipeline classifies duplicates/tweaks automatically while barring unreviewed runs from `INDEPENDENTLY_VALIDATED_NOVEL`. |
