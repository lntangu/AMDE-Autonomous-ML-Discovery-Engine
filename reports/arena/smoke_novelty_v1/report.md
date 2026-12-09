# AMDE Championship Arena Report — `smoke_novelty_v1`

- **Protocol Version:** `1.0.0`
- **Championship:** `novelty`
- **Suite:** `smoke`
- **Officiality:** `SMOKE_NON_OFFICIAL`
- **Seeds:** `[11]`

> **NOTICE (NON-OFFICIAL RUN):** This report summarizes a local/community run and is **not** an official Championship Arena standing.

## Overall Standings

| Rank | Entrant ID | Mean Rank | Median Rank | Win Rate | Elo (Secondary) | Failures |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `baseline_adam` | 2.7500 | 2.5000 | 0.7500 | 1583.9000 | 0 |
| 2 | `cand_rediscovered_adam_v1` | 2.7500 | 2.5000 | 0.7500 | 1585.7000 | 0 |
| 3 | `cand_softsign_tanh_v1` | 2.7500 | 2.5000 | 0.7500 | 1592.4000 | 0 |
| 4 | `baseline_adamw` | 3.7500 | 4.0000 | 0.6071 | 1525.7000 | 0 |
| 5 | `baseline_lion` | 4.7500 | 4.5000 | 0.4643 | 1475.5000 | 0 |
| 6 | `baseline_momentum` | 4.7500 | 5.0000 | 0.4643 | 1491.8000 | 0 |
| 7 | `cand_sign_momentum_param_v1` | 6.7500 | 7.0000 | 0.1786 | 1400.0000 | 0 |
| 8 | `baseline_sgd` | 7.7500 | 8.0000 | 0.0357 | 1345.0000 | 0 |

## Four-Layer Novelty & Prior-Art Screening

| Candidate ID | Novelty Class | Nearest Prior Art | Combined Similarity | Canonical Hash |
|---|---|---|---:|---|
| `cand_rediscovered_adam_v1` | `REDISCOVERY` | `adam` | 1.0000 | `2e8616f06d1d` |
| `cand_sign_momentum_param_v1` | `PARAMETER_VARIANT` | `momentum` | 0.8189 | `d94047002119` |
| `cand_softsign_tanh_v1` | `FUNCTIONAL_VARIANT` | `sophia_diagonal_clip_ref` | 0.7326 | `89081bd17e72` |
