# One-Day prelaunch runbook

**Current decision: NO-GO.** This runbook is for review and future prelaunch qualification. It does not authorize opening the Championship.

## Before any official start

Install the repository and observatory dependencies in the intended environment (`python -m pip install -e ".[observatory]"`) before invoking the module CLI.

1. Check out the reviewed `research/amde-gc2-one-day` commit and record `git rev-parse HEAD`.
2. Confirm the workspace is clean and `python scripts/verify_manifest.py` passes.
3. Run `python -m amde.arena.gc2.cli validate-one-day --protocol docs/championship/one-day/protocol_one_day_2_1_0.json --campaign docs/championship/one-day/campaign_one_day.yaml` and `python -m amde.arena.gc2.cli one-day-preflight --repo-root . --mode OFFICIAL_SANDBOXED --staging-dir <staged-data-root>`.
4. Require every official preflight gate to report `PASS`. A demo-ready result is not an official-ready result.
5. On a Linux host, start the Docker daemon and run the existing image qualification workflow for all ten Main Track images. Verify effective runtime settings from the running containers, including user, network, mounts, capabilities, PID, CPU and memory limits, and shutdown behavior.
6. Re-run dataset byte hashes and manifest alignment on the official host. Capture exact tool versions, image digests, host resource limits, UTC clock source, and staged-data root identity.
7. Obtain an independent statistical review that resolves the NO-GO items in `statistical_analysis_plan.json`. It must name the exact candidate SHA and verify the estimand, missingness/failure policy, margin, numerical confidence-sequence inversion, and error-control argument.
8. Demonstrate durable campaign checkpointing and recovery before relying on crash-resume. Current One-Day code does not provide it.
9. Run a complete non-official rehearsal on the target Linux/Docker environment, then verify the event chain, evidence bundle, API/SSE reconnect, telemetry scope, and clean shutdown.
10. Confirm that the 24-hour plan is supported by measured adapter runtimes or explicitly define the permissible `INCONCLUSIVE`/tie behavior at the deadline. Do not weaken inference to fit the clock.
11. Obtain owner authorization separately before the actual official start. Until then, do not start the official campaign or publish official standings.

## Current blocking gates

- Statistical guarantee: not justified for the fixed deterministic dataset frame; SAP is `NO_GO`.
- Runtime: the ten-way tie model has P90 35.8 hours and every one of 1,000 simulated tie runs exceeded 24 hours.
- Containers: Docker daemon unavailable in the local environment; official images not runtime-qualified.
- Observatory: public real-time API routes were not available in the observed Cloudflare deployment.
- Recovery: no One-Day campaign resume/checkpoint path.
- Independent review: must bind a PASS or an explicit non-GO disposition to the exact final candidate SHA.

## Local non-official commands

```powershell
python scripts/gc2_hardware_probe.py --skip-adapters --probe-budget-s 12 --max-workers 2 --out reports/generated/gc2_one_day_hardware_probe.json
python scripts/gc2_one_day_rehearsal.py --executor-mode fast_real_data --max-entrants 2 --max-workers 2 --n-stage-a 8 --n-stage-b 12 --time-budget-s 4 --min-confirmation-datasets 12 --out reports/generated/gc2_one_day_rehearsal.json
python -m amde.arena.gc2.cli one-day-preflight --repo-root . --mode DEMO_NON_OFFICIAL --staging-dir <staged-data-root>
```

These commands are bounded rehearsal/probe commands and must retain the `NON-OFFICIAL` label.
