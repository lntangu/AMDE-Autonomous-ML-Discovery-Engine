# QUAL-003 (`Q-10`) — Self-Contained External Operator Handoff Packet

**Status:** **`CLOSED / PASS`** (`QUAL003_HOST_REPLAY_VERIFIED=true`, `QUAL003_VERIFIED=true`, `QUAL003_EXTERNAL_OPERATOR_RECEIPT=VALID`, `AIM_ULTRA_GO=YES` — closed 2026-12-24 via [`QUAL003_EXTERNAL_RECEIPT.json`](QUAL003_EXTERNAL_RECEIPT.json), SHA-256 `b094f1472313d324c748ef823f0671d7dd8a4453a48fe47986f5b39d84042a0e`, validator exit `0`, `clears_full_q10=true`)  
**Replay Package:** [`docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json`](QUAL003_REPLAY_PACKAGE.json)  
**Canonical LF SHA-256:** `42ad1edc4a466c156124bb1ffe254ac002c9d32a6cd14a2accddab1d76bc3eb5`  
**Prior Cloud-VM Replay (NOT third-party Q-10):**
- GitHub Actions run `51564889192` (`81ddb04`), `execution_kind="github_hosted_runner"`, receipt SHA-256 `e4dc7f57f31172b1281c3a61b2d24505b11bbe67c321bdb9f826c47a835056ab`, `outcome="VERIFIED_MATCH"`, `max_abs_diff=0.0`, `actual_final_loss=1.7705939446673966`.
- Rejected strictly by `--mode external-operator` (`rc=1`, `clears_full_q10=false`).

## 1. Who May Execute This Packet

An **independent third-party human operator** who:
- Does **NOT** use the author's primary workstation (`Windows-11-10.0.26300-SP0`) or OS account.
- Independently controls/administers the replay host (separate Linux/macOS/Windows machine or self-managed VM).
- Does **NOT** copy or relabel a prior GitHub-hosted runner receipt.

## 2. Environment Requirements

- Python `>=3.10,<3.15` (CPU-only; no GPU, no PyTorch, no model weights, no outbound network needed after checkout).
- Dependencies: `numpy>=1.24`, `pandas>=2.0`, `psutil>=5.9`, `scikit-learn>=1.3`, `pytest>=7`.
- Exact candidate commit SHA checked out with `git config core.autocrlf false`.

## 3. Exact Execution Commands

```bash
git config --global core.autocrlf false
git clone https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine.git
cd AMDE-Autonomous-ML-Discovery-Engine
git checkout <CANDIDATE_COMMIT_SHA>
python3 -m pip install "numpy>=1.24" "pandas>=2.0" "psutil>=5.9" "scikit-learn>=1.3" "pytest>=7"
python3 -m pip install --no-deps -e .

# 1. Verify immutable package SHA-256 (must equal 42ad1edc4a466c156124bb1ffe254ac002c9d32a6cd14a2accddab1d76bc3eb5)
python3 -c "import hashlib, pathlib; h=hashlib.sha256(pathlib.Path('docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json').read_bytes()).hexdigest(); print(h); assert h=='42ad1edc4a466c156124bb1ffe254ac002c9d32a6cd14a2accddab1d76bc3eb5'"

# 2. Execute deterministic replay and emit receipt JSON (replace operator_attestation with your real statement)
python3 - <<'EOF'
import datetime, hashlib, json, pathlib, platform, subprocess, sys, tempfile
from amde.aim_ultra.artifacts import write_evidence_bundle, replay_and_verify_bundle

pkg_path = pathlib.Path("docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json")
pkg_bytes = pkg_path.read_bytes()
pkg_sha = hashlib.sha256(pkg_bytes).hexdigest()
assert pkg_sha == "42ad1edc4a466c156124bb1ffe254ac002c9d32a6cd14a2accddab1d76bc3eb5"
pkg = json.loads(pkg_bytes.decode("utf-8"))
rm = pkg["replay_manifest"]

with tempfile.TemporaryDirectory() as td:
    bundle_dir = pathlib.Path(td) / rm["bundle_id"]
    write_evidence_bundle(
        bundle_dir,
        bundle_id=rm["bundle_id"],
        manifest={"package": pkg["schema_version"], "qualification_gate": pkg["qualification_gate"]},
        replay_manifest=rm,
    )
    res = replay_and_verify_bundle(bundle_dir).to_dict()

commit_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
receipt = {
    "schema_version": "aim_ultra.qual003_external_receipt.v1",
    "qualification_gate": "QUAL-003",
    "package_sha256": pkg_sha,
    "commit_sha": commit_sha,
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "operator_host_fingerprint_non_pii": platform.platform(),
    "python_version": sys.version.split()[0],
    "execution_kind": "independent_external_operator",
    "operator_attestation": "REPLACE_WITH_REAL_ATTESTATION_CONFIRMING_NON_AUTHOR_HOST_AND_ACCOUNT",
    "note": "Independent third-party operator execution.",
    "replay_result": res,
}
pathlib.Path("QUAL003_EXTERNAL_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print("Wrote QUAL003_EXTERNAL_RECEIPT.json")
EOF

# 3. Run independent contract & validator tests
PYTHONPATH=. python3 -m pytest tests/aim_ultra/test_c3_c4_and_qual001_ingestion.py tests/aim_ultra/test_qual003_receipt_validator.py -v
```

## 4. Receipt Schema & Strict Acceptance Policy

Allowed top-level keys (strict RFC 8259 JSON; no duplicate keys, no `NaN`/`Infinity`, no secrets/PII, no symlinks):
- `schema_version`: `"aim_ultra.qual003_external_receipt.v1"`
- `qualification_gate`: `"QUAL-003"`
- `package_sha256`: `"42ad1edc4a466c156124bb1ffe254ac002c9d32a6cd14a2accddab1d76bc3eb5"`
- `commit_sha`: exact 40-hex commit SHA tested
- `timestamp_utc`: valid ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`)
- `operator_host_fingerprint_non_pii`: non-PII `platform.platform()` (must not contain `windows-11-10.0.26300-sp0`)
- `python_version`: Python version string
- `execution_kind`: `"independent_external_operator"`
- `operator_attestation`: >=16-character honest operator statement confirming independent host/account execution (optionally accompanied by a detached GPG/SSH signature `QUAL003_EXTERNAL_RECEIPT.json.asc` or `.sig` sent to the maintainer)
- `note`: optional human note
- `replay_result`: exact output of `replay_and_verify_bundle(...).to_dict()` requiring:
  - `outcome == "VERIFIED_MATCH"`
  - `bundle_id == "discovery_slice_001"`
  - `bundle_files_verified == true`
  - `digest_matched == true` (`1b40dadb501109bb628832e781001ed0457469eea0889992a9f9eb26b2ecdb21`)
  - `value_matched == true`
  - `max_abs_diff == 0.0`
  - `expected_final_loss == 1.7705939446673966`
  - `actual_final_loss == 1.7705939446673966`

## 5. Maintainer Validation Command (On Receipt Delivery)

```bash
python3 scripts/aim_ultra/validate_qual003_receipt.py --receipt QUAL003_EXTERNAL_RECEIPT.json --mode external-operator
```

Required output to clear `QUAL003_VERIFIED`:
- Exit code `0`
- `"valid": true`
- `"error_count": 0`
- `"clears_full_q10": true`

**Closed 2026-12-24:** Genuine external operator receipt received at `docs/aim-ultra/QUAL003_EXTERNAL_RECEIPT.json` (`b094f1472313d324c748ef823f0671d7dd8a4453a48fe47986f5b39d84042a0e`, `Windows-10-10.0.19045-SP0` / Py `3.14.5`, `commit_sha=05d790aecfe5a555b72823e226255928cacfa2fc`) and validated with exit `0`, `valid=true`, `error_count=0`, `clears_full_q10=true`. *(Validator confirms contract compliance with the supplied attestation; does not cryptographically authenticate the human operator.)*
