# Contributing to AMDE v6

## Development Setup

```bash
git clone https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine.git
cd AMDE-Autonomous-ML-Discovery-Engine
python -m pip install -e ".[dev,tabular]"
```

## Mandatory Pre-PR Verification Gates

1. Compile check: `python -m compileall -q src scripts tests`
2. SHA-256 manifest regeneration & verification:
   ```bash
   python scripts/generate_manifest.py
   python scripts/verify_manifest.py
   ```
3. Full qualification suite: `python scripts/run_full_test_suite.py --integration-timeout 240 --total-timeout 1200`
4. Web PWA static check (if editing `web/`): `python scripts/v6/verify_web_pwa.py`

## Contribution Rules

- Keep v5.x production AutoML APIs backward-compatible.
- Never embed API tokens or secrets in source, tests, or web assets.
- Do not relax assertions or skip tests to pass CI.
- Report negative or mixed benchmark findings honestly alongside positive results.
