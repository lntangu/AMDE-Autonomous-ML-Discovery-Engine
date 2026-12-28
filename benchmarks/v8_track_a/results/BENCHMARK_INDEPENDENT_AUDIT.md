# AMDE V8 Track-A Benchmark — Independent Audit Receipt

- **Full-benchmark GitHub Actions run IDs:** `52225559410` (`7` frameworks), `52225999514` (`tpot`, `lightautoml`)
- **Cohort (`BENCHMARK_TASKS.json` SHA-256):** `a30a90b196011b80ff2dae20924431f29332aab75c6546112ad8d58f30aa5f89` (`31` datasets; `0` `P-HOLDOUT-LOCKED` overlap)
- **Container `env_*.json` verification:** `9/9` verified (`cpu.max="200000 100000"`, `memory.max="2147483648"`, `memory.swap.max="0"`, `OMP_NUM_THREADS=2`, `CUDA_VISIBLE_DEVICES=""`)
- **Total raw JSONL records:** `837` (`31 × 3 × 9`, `0` missing, `0` duplicates, `0` `oom_kill` events)
- **Records with `cgroup_before` JSON populated (`2 vCPU / 2 GiB`):** `827/837` (the `10` omitted records are `tpot` `ERROR` exceptions written inside `_child_main`'s `except Exception` branch; `env_tpot.json` confirms the container itself ran under `200000 100000` / `2147483648` / `0` swap)
- **Aggregated records:** `837` (failures: `10`, all in `tpot`)
- **Raw JSONL SHA-256 checksums:**
  - `amde_v7_1_1_full.jsonl`: `4903f4fd23a13e7a97671a08fa52d4df77ec22a460e21412efd68c88f15ff04e`
  - `amde_v8_automl_full.jsonl`: `810565a0a5325edf82c687f44c2af484287ab7d3b0d00d8d9cffdf714a3d0491`
  - `autogluon_tabular_full.jsonl`: `eb3ae054083761056ff81cf9d8ecb2a33f7b9e0c2d606f64051a1c61dd0a4770`
  - `flaml_full.jsonl`: `16726e3b97cda06bac34a1bb69392ffa24575b0e371b2b6a53922c1190298c67`
  - `lightautoml_full.jsonl`: `521aac9cfd3fd04fe4f8b3b47de140860e273ba53aa96b1145af20c492259fb6`
  - `mljar_supervised_full.jsonl`: `a88208c1b52ec851d085abde25e80bff425db572949f3486fabe47c0d0633234`
  - `sklearn_hgb_full.jsonl`: `c9ded497e2379c347807b3d16f533cc5ea57e934cbe44775932c51a1dcca0ae4`
  - `sklearn_rf_full.jsonl`: `57b54064ba9d7510a4fbf4fa5f6c51877308be073a2bbcc7328caf56f64d3265`
  - `tpot_full.jsonl`: `2e54a5870dba61ac6e3e9345018d6ffb636c4e658e6bfafddca8b3be26d8d351`

## Independent `rerun5` Raw JSONL SHA-256 Checksums (`52245557498`)

- `amde_v7_1_1_rerun5.jsonl`: `59d0d9905ce8f9223e74249f1b2c0e875b0b7c14aad0d5f8b9f570d0ec3e7819`
- `amde_v8_automl_rerun5.jsonl`: `d8a787d3ebeea67a1bcc597c007f493b4abfbebac4cfed956e3b2a621cdcaf42`
- `autogluon_tabular_rerun5.jsonl`: `86e32cf9ca116eb7c5155a042a8339d88bbbfa22819864ace61b30dd3d85f9ad`
- `flaml_rerun5.jsonl`: `766931870621288dbd2b2c08513c7010cb01105f1a83d917cb1fc7c5a0724700`
- `lightautoml_rerun5.jsonl`: `9167f66639f695f2df97b87236eefb29fbd043d46ae5cbcd450eb92babbc2c47`
- `mljar_supervised_rerun5.jsonl`: `1988973fdc5bce9ce283004efd30010bed903606dcd46147488108f487828bd9`
- `sklearn_hgb_rerun5.jsonl`: `7e700993485bb54c4854eeef6941ac37abb9025a1a2e85b95b76af3d706e31b7`
- `sklearn_rf_rerun5.jsonl`: `dd731e6237d58238b9bb7ab74091b165b765fd0fd74f87f93b2233bae1d6869f`
- `tpot_rerun5.jsonl`: `a426143b3f32bd8a6d6603715c2a2c194820e783e52a100f25b48790eb37d6be`

## Archived Provenance Receipts (Added 2026-12-28 Before 30-Day Artifact Expiry)
- `env_rerun5/` (`9` `env_*.json` + `9` `pip_freeze_*.txt` from run `52245557498`): `pip_freeze_*.txt` `9/9` identical to `env_full/`; `env_*.json` differs on `stage` (`9/9`) and `platform` (`azure -> aws` on `amde_v7_1_1`, `sklearn_hgb`, `sklearn_rf`).
- `provenance/base_image_digest.txt`: `python@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76` (identical across all `18` jobs).
- `provenance/host_info_summary.json`: structured OS/kernel/CPU/RAM/cgroup summary for all `18` AWS/Azure GitHub-hosted jobs.
