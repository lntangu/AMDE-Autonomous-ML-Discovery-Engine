# One-Day runtime feasibility report

**Status: NO-GO for a 24-hour guarantee across all regimes.** The current runtime figures are a mixture of local measurements and a Monte Carlo feasibility model. Modeled values are not measured contestant performance.

## Environment observed

- Windows 11 host, Intel i7-8850H, 6 physical cores / 12 logical threads, 31.78 GB RAM.
- Quadro P2000 detected with 4 GB VRAM. GPU telemetry is not wired to the One-Day orchestrator; this discovery is not evidence of GPU execution or GPU qualification. GPU entrants remain a separate track.
- WSL2 configured for 6 processors, 12 GB RAM, and 4 GB swap.
- Docker CLI is installed, but the Linux Docker daemon was unavailable at probe time. Container quotas, PID limits, and actual Docker execution were therefore not measured in the local rehearsal.
- Staged data directory contained 64 task directories and was marked ready. The 62 campaign data/schema pairs passed byte-level SHA-256 verification; the staged source bytes are approximately 0.18 GB.
- Thermal sensors were not measurable. Do not infer thermal headroom from the short pilot.

See `reports/generated/gc2_one_day_hardware_probe.json` for the probe details, `reports/generated/gc2_one_day_rehearsal.json` for the non-official pilot, and `reports/generated/gc2_one_day_simulation.json` / `reports/generated/gc2_one_day_simulation_validation_50.json` for the integrated simulation outputs.

## Bounded local rehearsal (measured)

The safe pilot completed in 83.447 seconds. It executed 110 runs for 2 entrants over 8 Stage A and 12 Stage B dataset splits, using a lightweight sklearn executor and 4-second per-run budget. It exercised protocol and registry validation, split loading, sequential screening, confirmation, event-chain validation, evidence bundles, and official/demo isolation. Verdict: `INCONCLUSIVE`. It was explicitly `DEMO_NON_OFFICIAL`; it did not run official entrant adapters or Docker containers, did not test all ten entrants, and did not demonstrate crash-resume.

## Feasibility model (simulated)

The local model used 1,000 Monte Carlo repetitions per regime and the declared single-active-Main-Track-entrant policy. It includes tier-specific budgets, modeled startup/container overhead, confirmation, and Stage C/D reserve. It does not use measured official adapter durations because no official Docker run was possible.

| Regime | P50 | P90 | P99 | Expected attempts | Estimated P(exceed 24h) |
|---|---:|---:|---:|---:|---:|
| Clear winner | 12.42 h | 13.62 h | 14.06 h | 469 | 0/1,000 |
| Moderate gap | 17.12 h | 18.97 h | 19.93 h | 623 | 0/1,000 |
| Ten-way tie | 34.25 h | 35.80 h | 36.10 h | 1,173 | 1,000/1,000 |

The zero/one Monte Carlo estimates are model outputs. A zero count in 1,000 simulations does not establish zero risk or meet the 1% target. The separate integrated 500-rep simulation reports approximately 850 attempts and 23.83 hours in the clear-winner regime, with zero certified winners and 100% `INCONCLUSIVE`. That contradicts the feasibility model's 469 attempts and 12.42-hour clear-winner median. The two simulations use different decision/workload assumptions; the feasibility model is optimistic and is not a validated forecast until reconciled against the integrated execution model. Under the current candidate, statistical assumptions are not established, so confirmation returns `INCONCLUSIVE`; tie certification is also disabled. The existing GC2 2.0.0 budget is 1,367 attempts, but attempt count alone is not a runtime comparison because the protocols allocate runs differently and serially.

## Bottlenecks and disposition

The largest modeled cost is serial execution of the ten Main Track entrants, followed by the 640-run Stage A work when no candidate can be eliminated, up to 300 Stage B runs, Stage C/D work, and per-container startup. The deterministic stratified scheduler does not optimize expected information per compute, and its calibration ordering currently uses estimated runtime rather than a validated information-gain objective. No claim of information-optimal allocation is made.

**Disposition:** the feasibility model and integrated simulation disagree materially even in the clear-winner regime. Neither establishes operational feasibility. The tie model's 35.8-hour P90 is not a certified bound, and the current confirmation path remains inconclusive because the statistical plan is NO-GO. Reconcile the two models and run full Docker adapter pilots before revising any deadline.
