# Documentation Path Migration Map

All 25 documents formerly placed in `docs/adr/`, `docs/audit/`, and `docs/v8/` were moved via `git mv` into canonical topical directories. Historical immutable files (e.g., `evidence/phase_ac_artifact_identity.json`) retain their original path strings for provenance.

| Old Path | New Canonical Path | Pre-Move SHA-256 |
|---|---|---|
| `docs/adr/ADR-0001-language-selection.md` | [docs/design-decisions/ADR-0001-language-selection.md](design-decisions/ADR-0001-language-selection.md) | `fbbf4f98cd3c5e26dde0920b49fba558a86707c60145688b59309212ce305faf` |
| `docs/adr/ADR-0002-ieee754-and-serde-contract.md` | [docs/design-decisions/ADR-0002-ieee754-and-serde-contract.md](design-decisions/ADR-0002-ieee754-and-serde-contract.md) | `7316ab01f8bfaaa532ab49593a5b6f9ca97cf468d7be0c78754722b77806a6c3` |
| `docs/adr/ADR-0003-canonical-ledger-and-resources.md` | [docs/design-decisions/ADR-0003-canonical-ledger-and-resources.md](design-decisions/ADR-0003-canonical-ledger-and-resources.md) | `60615ab4a588b6e1181eb8197f8f563c47446c72d1230d1b7e3a02fb262a0c34` |
| `docs/adr/ADR-0004-aim-ultra-ga-adapter.md` | [docs/design-decisions/ADR-0004-aim-ultra-ga-adapter.md](design-decisions/ADR-0004-aim-ultra-ga-adapter.md) | `2e020fc25b858d578c48a3fa281368044f2bf9971d278ef3f06daae81f99596d` |
| `docs/v8/V8_SLICE4_DESIGN.md` | [docs/design-decisions/V8_SLICE4_DESIGN.md](design-decisions/V8_SLICE4_DESIGN.md) | `bac30c6913390ed97c0ea89452ae6f1c7435a2c953b8a354473ca9aeda7aa928` |
| `docs/v8/V8_ARCHITECTURE_SPEC.md` | [docs/architecture/V8_ARCHITECTURE_SPEC.md](architecture/V8_ARCHITECTURE_SPEC.md) | `ead19ea75042bc5c900ce0adc3656ed0097eec0b866c0433f0a964e5b82a8db5` |
| `docs/v8/FINAL_ARCHITECTURE_GAP_MATRIX.md` | [docs/architecture/FINAL_ARCHITECTURE_GAP_MATRIX.md](architecture/FINAL_ARCHITECTURE_GAP_MATRIX.md) | `2480e6936368ad1d4e6203783caa3fc0ec0c5d8bbaf056216e317ca61139dfce` |
| `docs/v8/SECS_COMPATIBILITY_MAP.md` | [docs/roadmap/SECS_COMPATIBILITY_MAP.md](roadmap/SECS_COMPATIBILITY_MAP.md) | `a3c494a58d6fe85a46bcd6337e3d161b88a578290a4b4ede62723a6a8f971eeb` |
| `docs/v8/INSTALL_AND_CLI_GUIDE.md` | [docs/user-guides/INSTALL_AND_CLI_GUIDE.md](user-guides/INSTALL_AND_CLI_GUIDE.md) | `e46070515a9633be3f6d1005fc3c1f94f6f4e30cb4368bfa2ab17993c5eaa6e1` |
| `docs/v8/KAGGLE_READINESS_REPORT.md` | [docs/integrations/KAGGLE_READINESS_REPORT.md](integrations/KAGGLE_READINESS_REPORT.md) | `b310b36e5513d0320aea7909dc26ef72d5d79675bb99425a8bfc09f71eab219c` |
| `docs/v8/SECURITY_AND_SUPPLY_CHAIN_REPORT.md` | [docs/security/SECURITY_AND_SUPPLY_CHAIN_REPORT.md](security/SECURITY_AND_SUPPLY_CHAIN_REPORT.md) | `9eaa70c3477deaecb9c80789136a64d56f9f2de7934660922a4785c8c3e7c9cc` |
| `docs/audit/V75_CROSS_PLATFORM_RC_AUDIT.md` | [docs/compatibility/V75_CROSS_PLATFORM_RC_AUDIT.md](compatibility/V75_CROSS_PLATFORM_RC_AUDIT.md) | `69fd6f225807f320b0ec591fe54cb895ff3f3d03b91208c4c7b7d47172169ee0` |
| `docs/audit/V75_FOUNDATION_AUDIT.md` | [docs/internal/V75_FOUNDATION_AUDIT.md](internal/V75_FOUNDATION_AUDIT.md) | `95f5cef7fa23f7a92142af97e45f29767cd73ffa4676c5394c410f369da64785` |
| `docs/audit/V75_FOUNDATION_FREEZE_REPORT.md` | [docs/releases/V75_FOUNDATION_FREEZE_REPORT.md](releases/V75_FOUNDATION_FREEZE_REPORT.md) | `ea973c61fad260d06756f9a59690d050d5193f2fa0a0bb1feb23814330ded798` |
| `docs/v8/V8_PRIVATE_RC_AUDIT.md` | [docs/releases/V8_PRIVATE_RC_AUDIT.md](releases/V8_PRIVATE_RC_AUDIT.md) | `6c0dcfc381604a201c5d3bb46930ce9706aca94dd6d2a399b15268539f76efa7` |
| `docs/v8/RELEASE_REPORTS_CLASSIC_AIM_FULL.md` | [docs/releases/RELEASE_REPORTS_CLASSIC_AIM_FULL.md](releases/RELEASE_REPORTS_CLASSIC_AIM_FULL.md) | `45da29e85b5ede735e2a76153798cf1b045b577828c08d5b4fa056199add634d` |
| `docs/v8/V8_FINAL_RC_CLOSEOUT_AND_GA_DECISION.md` | [docs/releases/V8_FINAL_RC_CLOSEOUT_AND_GA_DECISION.md](releases/V8_FINAL_RC_CLOSEOUT_AND_GA_DECISION.md) | `77bc010f1daeed26e3fe336732add2bcd68781ff6cb0426cdd60011551ced42a` |
| `docs/v8/V8_SLICE1_SLICE2_AUDIT.md` | [docs/research/V8_SLICE1_SLICE2_AUDIT.md](research/V8_SLICE1_SLICE2_AUDIT.md) | `0d8f19f868dbc395371f64c9b46a69a8a95c501c45aeb196a6b6825901938bc3` |
| `docs/v8/PHASE_AA_VALIDATION_AND_ACCEPTANCE_REPORT.md` | [docs/research/PHASE_AA_VALIDATION_AND_ACCEPTANCE_REPORT.md](research/PHASE_AA_VALIDATION_AND_ACCEPTANCE_REPORT.md) | `709a47e25b9ba1814b21bf295ebc4e419b8abb6663ee68b0364a7c02bbf73c1e` |
| `docs/v8/PHASE_AB_VALIDATION_AND_ACCEPTANCE_REPORT.md` | [docs/research/PHASE_AB_VALIDATION_AND_ACCEPTANCE_REPORT.md](research/PHASE_AB_VALIDATION_AND_ACCEPTANCE_REPORT.md) | `7603fddb8ee4b5c08eb2fef2d627efe5b169f57629275c2e5c4b10e0fb65496c` |
| `docs/v8/PHASE_AC_VALIDATION_AND_ACCEPTANCE_REPORT.md` | [docs/research/PHASE_AC_VALIDATION_AND_ACCEPTANCE_REPORT.md](research/PHASE_AC_VALIDATION_AND_ACCEPTANCE_REPORT.md) | `e03047de18eb4744a73f48bf828cd644a714b59f8f574867512ebd433921e350` |
| `docs/v8/PHASE_AD_VALIDATION_AND_ACCEPTANCE_REPORT.md` | [docs/research/PHASE_AD_VALIDATION_AND_ACCEPTANCE_REPORT.md](research/PHASE_AD_VALIDATION_AND_ACCEPTANCE_REPORT.md) | `0c5a9d311fdfbc8ef199e42272c83766fca3fefcda7096dc5a7c1c26b55f1414` |
| `docs/v8/PHASE_AE_VALIDATION_AND_ACCEPTANCE_REPORT.md` | [docs/research/PHASE_AE_VALIDATION_AND_ACCEPTANCE_REPORT.md](research/PHASE_AE_VALIDATION_AND_ACCEPTANCE_REPORT.md) | `d8e967185ea855f7e3240647e6ae926bd93c223190a289bcd93b0902c96f2ebc` |
| `docs/v8/V8_SLICE2_METRIC_AUDIT_CORRECTION.md` | [docs/benchmarks/V8_SLICE2_METRIC_AUDIT_CORRECTION.md](benchmarks/V8_SLICE2_METRIC_AUDIT_CORRECTION.md) | `cbc0a2a76674f5b8e34c5ce8a07d85e2062e3f9624398202b22bf34e0530b73d` |
| `docs/v8/V8_SLICE4_QUALIFICATION_REPORT.md` | [docs/benchmarks/V8_SLICE4_QUALIFICATION_REPORT.md](benchmarks/V8_SLICE4_QUALIFICATION_REPORT.md) | `c40af47f318022f60735246a574046a9ddc50429298712de45f0a9975d817402` |
