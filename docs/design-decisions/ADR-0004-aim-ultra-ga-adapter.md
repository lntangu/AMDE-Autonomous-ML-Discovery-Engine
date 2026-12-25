# ADR-0004 — AIM ULTRA GA Integration via Read-Only Versioned Adapter

- **Status:** `ACCEPTED`
- **Upstream Anchor:** `aim-ultra-ga-20261224` @ `8122a3351200aab06ead76271b856b61373308eb` (`SCHEMA_VERSION = "4.0.0"`, `QUAL-003` receipt SHA-256 `b094f147...`, LF replay package `42ad1edc...`).
- **Decision:**
  - Never modify upstream AIM ULTRA GA code, tags, receipts, or reopen AIM ULTRA SLM work (`DEPRECATED_BY_PRODUCT_DECISION`).
  - Expose AIM ULTRA GA exclusively through `amde_v75.adapters.aim_ultra_ga.AimUltraGaAdapter` using `BoundedSubprocessRunner` (`shell=False`, sanitized `env`, finite `timeout=`, process-tree cleanup).
  - Any AIM ULTRA error or timeout returns `AdapterResult(ok=False, error_class=..., message=...)`; Core Runtime and Classic AutoML continue unaffected.
