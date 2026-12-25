# Experimental Dataset Provenance

- **Phase AB (17 real datasets, 11 clf / 6 reg):** [`evidence/phase_ab_corpus_manifest.json`](../../evidence/phase_ab_corpus_manifest.json)
- **Phase AC (35 unique families: 17 AB dev + 18 AC held-out):** [`evidence/phase_ac_corpus_manifest.json`](../../evidence/phase_ac_corpus_manifest.json)
- **License boundary:** OpenML `Public` is **not** an SPDX license (`UNSPECIFIED_NOT_SPDX`). No raw datasets are redistributed inside this repository.
- **Duplicate row audit:** 13/35 datasets contain exact duplicate rows (e.g., `openml_4534`: `5270`, `openml_44`: `394`, `openml_1464`: `246`); guarded via `GroupKFold`.
