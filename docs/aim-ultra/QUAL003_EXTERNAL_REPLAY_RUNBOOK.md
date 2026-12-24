# QUAL-003 (`Q-10`) — Independent External Host/Operator Replay Runbook

**Status:** `BLOCKED_EXTERNAL` (awaiting independent external host/operator execution)  
**Replay Package:** `docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json`  
**Replay Package SHA-256 (canonical Git LF blob):** `42ad1edc4a466c156124bb1ffe254ac002c9d32a6cd14a2accddab1d76bc3eb5` *(prior Windows CRLF working-copy digest `71609d84232aa5600d5bab681b4d5fecdbef1b39be71eb5bcd477f255fda267f`)*  
**Bundle ID:** `discovery_slice_001`  
**Self-Certification Forbidden:** `true` (must NOT be executed on the primary authoring machine, OS user, or model-subagent environment)

## 1. Prerequisites (Independent External Host)

- Separate physical host, cloud VM, or CI runner **outside** the primary authoring host and OS user account.
- Python `>=3.10,<3.15` with `numpy>=1.24` (CPU-only; **no GPU, no PyTorch, no model weights, no outbound network needed** during replay).
- Clean checkout of the exact candidate commit SHA being qualified (or unpacked `amde_automl` wheel + `docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json`).

## 2. Step-by-Step Verification Checklist

1. **Verify package digest (fail closed on mismatch):**
   - Linux/macOS: `sha256sum docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json`
   - Windows PowerShell: `(Get-FileHash docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json -Algorithm SHA256).Hash.ToLower()`
   - Must equal: `42ad1edc4a466c156124bb1ffe254ac002c9d32a6cd14a2accddab1d76bc3eb5`

2. **Execute deterministic replay (`compiled_numpy`, `seed=42`, `steps=12`, `lr=0.05`):**
   ```bash
   PYTHONPATH=src python3 - <<'EOF'
import json, pathlib, platform, sys, tempfile
from amde.aim_ultra.artifacts import write_evidence_bundle, replay_and_verify_bundle
pkg = json.loads(pathlib.Path('docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json').read_text(encoding='utf-8'))
rm = pkg['replay_manifest']
with tempfile.TemporaryDirectory() as td:
    bundle_dir = pathlib.Path(td) / rm['bundle_id']
    write_evidence_bundle(
        bundle_dir,
        bundle_id=rm['bundle_id'],
        manifest={'package': pkg['schema_version'], 'qualification_gate': pkg['qualification_gate']},
        replay_manifest=rm,
    )
    res = replay_and_verify_bundle(bundle_dir).to_dict()
receipt = {
    'schema_version': 'aim_ultra.qual003_external_receipt.v1',
    'qualification_gate': 'QUAL-003',
    'package_sha256': '42ad1edc4a466c156124bb1ffe254ac002c9d32a6cd14a2accddab1d76bc3eb5',
    'operator_host_fingerprint_non_pii': platform.platform(),
    'python_version': sys.version.split()[0],
    'replay_result': res,
}
print(json.dumps(receipt, indent=2, sort_keys=True))
EOF
   ```

3. **Execute independent contract test suite:**
   ```bash
   PYTHONPATH=.:src python3 -m pytest tests/aim_ultra/test_c3_c4_and_qual001_ingestion.py -v
   ```

4. **Confirm all acceptance criteria:**
   - `replay_result.outcome == "VERIFIED_MATCH"`
   - `replay_result.bundle_files_verified == true`
   - `replay_result.digest_matched == true` (`1b40dadb501109bb628832e781001ed0457469eea0889992a9f9eb26b2ecdb21`)
   - `replay_result.value_matched == true`
   - `replay_result.actual_final_loss == 1.7705939446673966` (`max_abs_diff == 0.0`)
   - `pytest` exits `0` with `0` failures.
   - Zero secret values, tokens, or PII included in the returned receipt JSON.

5. **Return Receipt to Repository Owner:**
   - Save the receipt outside historical evidence JSONs (e.g. `docs/aim-ultra/QUAL003_EXTERNAL_RECEIPT.json`), record exact operator statement confirming non-author host/account execution, exact commit SHA, exact command exit codes, and SHA-256 of the receipt.
   - Only after an independent operator completes this and the evidence is verified may `QUAL-003` transition from `BLOCKED_EXTERNAL` to `VERIFIED` / `PASS`.

## 3. Author-Host Baseline (NOT Valid as External `Q-10` Proof)

- Author-host local replay check on 2026-12-24 (`Windows-11-10.0.26300-SP0`, Py `3.12.10`): `outcome=VERIFIED_MATCH`, `max_abs_diff=0.0`, `actual_final_loss=1.7705939446673966`, `digest_matched=true`. Retained strictly as baseline preflight — **does NOT clear `QUAL-003`**.
