# Historical Record — AMDE v6.0.0b1 Public Beta Guide

> **Superseded Release Notice:** AMDE **`v6.0.0` Stable** is now released on [PyPI (`amde-automl==6.0.0`)](https://pypi.org/project/amde-automl/) and [GitHub Releases (`v6.0.0`)](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v6.0.0). Install with `pip install amde-automl==6.0.0` and follow [Getting Started](GETTING_STARTED.md). The instructions below are preserved as historical documentation for the `6.0.0b1` prerelease cycle.

**Release:** `6.0.0b1` (PEP 440 prerelease; experimental research beta)  
**PyPI Project:** `amde-automl` (install with `--pre`; stable `5.x` users are unaffected by default `pip install amde-automl`)

---

## 1. Plain-Language Beta Notice

AMDE v6.0.0b1 introduces experimental symbolic optimizer discovery (`amde.v6` + `amde-v6` CLI) alongside the stable AMDE v5.x tabular AutoML library. In our audited Campaign 2 benchmarks:
- All safety, provenance, deduplication, PyTorch cross-check, and rollback systems passed verification.
- However, the automatically selected champion (`seed=37`) did **not** beat standard human-designed optimizers (`RMSProp`, `Adam`, `AdamW`, `Lion`) on out-of-distribution tasks (`0.4461` vs `0.8146` `RMSProp`). Expect experimental discovery variability when testing.

---

## 2. Three-Stage Beta Rollout Plan

### Stage A — Smoke Test (Initial Verification)
- Small set of developer & tester environments across Linux, Windows, macOS desktop/laptop browsers (PWA) and Python 3.10–3.14 clean venvs.
- Verify installation (`pip install --pre "amde-automl==6.0.0b1"`), `amde-v6 info --json`, `amde-v6 demo --budget 12`, and static PWA asset loading.

### Stage B — Community Testing (Volunteer Feedback)
- Open opt-in beta testing via GitHub Issues and the static Cloudflare Pages Free web portal.
- Collect reproducible bug reports containing OS, Python version, seed, CLI command, and traceback.

### Stage C — Expanded Access (Conditional)
- Only after Stage A & Stage B demonstrate installation stability, zero critical security issues, and clear OOD selection improvements.

---

## 3. Installation & Quickstart

```bash
# Core AMDE (v5 AutoML + v6 NumPy SE-QDM discovery)
pip install --pre "amde-automl==6.0.0b1"

# Optional PyTorch MLP verification support
pip install --pre "amde-automl[v6-torch]==6.0.0b1"

# Quick bounded CLI sanity check
amde-v6 info --json
amde-v6 verify --baseline adam
amde-v6 demo --budget 12 --seed 11
```

---

## 4. Feedback & Bug Report Template

Report defects on [GitHub Issues](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/issues/new) using:

```markdown
- **AMDE version:** 6.0.0b1
- **OS & Architecture:** e.g., Windows 11 x64 / Ubuntu 22.04 x64
- **Python version:** e.g., 3.12.x
- **Command or Script:** exact reproducible command (`--budget`, `--seed`)
- **Observed output / traceback:** paste text only (no personal files)
```

---

## 5. Rollback Procedure

To revert to stable v5.x at any time:

```bash
pip install --force-reinstall "amde-automl==5.0.1"
# Or install directly from git stable branch:
pip install --force-reinstall "git+https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine.git@release-amde-automl"
```

Web deployment rollback on Cloudflare Pages: promote any prior verified static deployment or redeploy from `release-amde-automl` via 1 click in Cloudflare Pages Deployments history.
