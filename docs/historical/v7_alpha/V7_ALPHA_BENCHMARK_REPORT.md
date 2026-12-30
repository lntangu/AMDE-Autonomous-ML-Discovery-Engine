# AMDE V7 Alpha Benchmark Evidence Report

Status: **no release-level comparative benchmark claim is supported**

## Current-candidate evidence

The executed Adult notebook is a single-seed usage demonstration. It checks that the pipeline can load the pinned OpenML dataset, split before fitting preprocessing, train, and write isolated artifacts. It does not compare AMDE against other AutoML systems under a pre-registered, multi-seed, equal-budget protocol. It therefore provides no comparative accuracy, speed, or superiority evidence.

The local E-Graph and Rust tests measure correctness and bounds, not performance. Debug-build timing is not benchmark evidence. No Alpha performance number is reported here.

## Historical reports

Earlier reports under `docs/v7/` contain historical experiment data and their original limitations. Their commits, build modes, and protocols differ from this candidate. They must not be described as evidence for `7.0.0a1` unless rerun on the exact candidate SHA under a reviewed protocol.

## Required benchmark protocol before a claim

- Freeze tasks, data versions, metrics, seeds, budgets, hardware/software environment, and exclusions before running.
- Use equal compute/evaluation budgets and repeated trials; preserve every failed or timed-out run.
- Separate discovery, validation, and sealed test data. Fit all transforms on training partitions only.
- Compare against named, version-pinned baselines and report per-task outcomes, uncertainty, and resource costs.
- Archive raw results, environment fingerprints, source SHA, commands, and checksums before summarizing.

## Conclusion

No SOTA, statistical superiority, universal speedup, or generalization claim is made for the current Alpha candidate.
