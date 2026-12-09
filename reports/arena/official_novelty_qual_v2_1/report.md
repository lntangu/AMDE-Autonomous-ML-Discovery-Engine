# AMDE Championship Arena Report — `official_novelty_qual_v2_1`

- **Protocol Version:** `1.0.0`
- **Championship:** `novelty`
- **Suite:** `full_v6`
- **Officiality:** `OFFICIAL_SANDBOXED`
- **Seeds:** `[11, 23, 37, 53, 71]`
- **Official Verdict:** `INCONCLUSIVE` — baseline_adamw has lower mean rank than baseline_adam, but difference is not statistically significant at alpha=0.05 (mean_diff=+0.0010, p=0.4219, n_units=8).

- **Statistical Units:** `n_independent_units=8` (`task_family`), `n_seeds=5`, `task_x_seed_observations=40`

## Overall Standings

| Rank | Entrant ID | Mean Rank | Median Rank | Win Rate | Elo (Secondary) | Failures | Holm p vs Ref |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `baseline_adamw` | 4.6250 | 2.0000 | 0.9667 | 2279.0000 | 0 | - |
| 2 | `baseline_adam` | 5.0000 | 2.5000 | 0.9633 | 2271.0000 | 0 | - |
| 3 | `amde_v6_no_egraph_seed23_3306b57868` | 22.8750 | 14.5000 | 0.7993 | 1949.6000 | 0 | - |
| 4 | `amde_v6_no_motifs_seed23_c39259eef4` | 24.7500 | 11.5000 | 0.7821 | 2001.4000 | 0 | - |
| 5 | `amde_v6_full_seed23_aa5c032f7c` | 25.5000 | 16.0000 | 0.7752 | 1960.6000 | 0 | - |
| 6 | `standard_gp_discovery_seed23_2f49b4ec6d` | 26.3750 | 27.0000 | 0.7672 | 1964.7000 | 0 | - |
| 7 | `standard_gp_discovery_seed23_adaaabd712` | 26.3750 | 27.0000 | 0.7672 | 1958.9000 | 0 | - |
| 8 | `standard_gp_discovery_seed23_726e81d46e` | 27.3750 | 25.0000 | 0.7580 | 1979.5000 | 0 | - |
| 9 | `amde_v6_no_egraph_seed23_86c22ec7a8` | 27.8750 | 18.0000 | 0.7534 | 1911.7000 | 0 | - |
| 10 | `optuna_tpe_discovery_seed53_044c3157e5` | 29.9375 | 35.5000 | 0.7345 | 1564.6000 | 0 | - |
| 11 | `amde_v6_full_seed37_ea7e19a061` | 37.1875 | 29.2500 | 0.6680 | 1881.8000 | 0 | - |
| 12 | `baseline_lion` | 39.3750 | 45.5000 | 0.6479 | 1602.2000 | 0 | - |
| 13 | `optuna_tpe_discovery_seed23_7bcec7f8f2` | 39.6250 | 37.0000 | 0.6456 | 1433.7000 | 0 | - |
| 14 | `amde_v6_no_behavioral_dedup_seed23_2f023353f2` | 39.8750 | 33.0000 | 0.6433 | 1667.6000 | 0 | - |
| 15 | `optuna_tpe_discovery_seed53_a7156a054b` | 40.1250 | 40.5000 | 0.6411 | 1519.1000 | 0 | - |
| 16 | `optuna_tpe_discovery_seed53_e013d6e0ba` | 40.3750 | 43.0000 | 0.6388 | 1415.0000 | 0 | - |
| 17 | `random_search_discovery_seed11_bc39bdbd72` | 41.2500 | 44.0000 | 0.6307 | 1465.8000 | 0 | - |
| 18 | `regularized_evolution_discovery_seed23_d54bc25b27` | 43.3750 | 36.5000 | 0.6112 | 1927.3000 | 0 | - |
| 19 | `amde_v6_full_seed11_53a0ae4b50` | 43.4375 | 34.2500 | 0.6107 | 1765.8000 | 0 | - |
| 20 | `amde_v6_full_seed53_0b05ae57f9` | 43.4375 | 34.2500 | 0.6107 | 1761.7000 | 0 | - |
| 21 | `amde_v6_no_behavioral_dedup_seed11_1b2bf1f55a` | 43.4375 | 34.2500 | 0.6107 | 1768.0000 | 0 | - |
| 22 | `amde_v6_no_behavioral_dedup_seed11_6ed30cd94f` | 43.4375 | 34.2500 | 0.6107 | 1767.8000 | 0 | - |
| 23 | `amde_v6_no_behavioral_dedup_seed11_a8bb5a41ad` | 43.4375 | 34.2500 | 0.6107 | 1767.6000 | 0 | - |
| 24 | `amde_v6_no_egraph_seed11_bff45bc582` | 43.4375 | 34.2500 | 0.6107 | 1777.7000 | 0 | - |
| 25 | `amde_v6_no_egraph_seed53_7ab3a7beb6` | 43.4375 | 34.2500 | 0.6107 | 1778.2000 | 0 | - |
| 26 | `random_search_discovery_seed53_21043e9088` | 43.4375 | 34.2500 | 0.6107 | 1801.4000 | 0 | - |
| 27 | `regularized_evolution_discovery_seed11_07f3a10db1` | 43.4375 | 34.2500 | 0.6107 | 1804.8000 | 0 | - |
| 28 | `regularized_evolution_discovery_seed11_1908beca2f` | 43.4375 | 34.2500 | 0.6107 | 1804.0000 | 0 | - |
| 29 | `regularized_evolution_discovery_seed11_1ad181a0d1` | 43.4375 | 34.2500 | 0.6107 | 1803.2000 | 0 | - |
| 30 | `regularized_evolution_discovery_seed53_4cd679d94f` | 43.4375 | 34.2500 | 0.6107 | 1798.5000 | 0 | - |
| 31 | `regularized_evolution_discovery_seed53_9c27abda20` | 43.4375 | 34.2500 | 0.6107 | 1797.6000 | 0 | - |
| 32 | `regularized_evolution_discovery_seed53_b223e9c601` | 43.4375 | 34.2500 | 0.6107 | 1796.8000 | 0 | - |
| 33 | `regularized_evolution_discovery_seed53_d34d8b07ca` | 43.4375 | 34.2500 | 0.6107 | 1795.9000 | 0 | - |
| 34 | `standard_gp_discovery_seed11_5f1d63024d` | 43.4375 | 34.2500 | 0.6107 | 1803.0000 | 0 | - |
| 35 | `standard_gp_discovery_seed11_c9d4e4b1b7` | 43.4375 | 34.2500 | 0.6107 | 1802.0000 | 0 | - |
| 36 | `standard_gp_discovery_seed53_03450b9276` | 43.4375 | 34.2500 | 0.6107 | 1797.3000 | 0 | - |
| 37 | `standard_gp_discovery_seed53_ce9779042e` | 43.4375 | 34.2500 | 0.6107 | 1796.4000 | 0 | - |
| 38 | `random_search_discovery_seed23_f7055665f9` | 43.6250 | 51.0000 | 0.6089 | 1484.8000 | 0 | - |
| 39 | `regularized_evolution_discovery_seed23_033a8464e4` | 44.1250 | 37.0000 | 0.6044 | 1934.6000 | 0 | - |
| 40 | `regularized_evolution_discovery_seed23_ceb79ce061` | 44.1250 | 37.0000 | 0.6044 | 1930.5000 | 0 | - |
| 41 | `amde_v6_no_egraph_seed53_3afde32156` | 45.2500 | 40.0000 | 0.5940 | 1638.9000 | 0 | - |
| 42 | `regularized_evolution_discovery_seed23_627db95d77` | 45.8750 | 38.5000 | 0.5883 | 1911.9000 | 0 | - |
| 43 | `random_search_discovery_seed37_131a5cd18a` | 48.1250 | 44.0000 | 0.5677 | 1614.3000 | 0 | - |
| 44 | `random_search_discovery_seed23_50a27ad56a` | 48.1875 | 52.0000 | 0.5671 | 1483.8000 | 0 | - |
| 45 | `amde_v6_full_seed23_23eb6a32cf` | 48.5000 | 38.5000 | 0.5642 | 1869.2000 | 0 | - |
| 46 | `optuna_tpe_discovery_seed71_4ae51baa38` | 49.2500 | 52.0000 | 0.5573 | 1415.5000 | 0 | - |
| 47 | `random_search_discovery_seed71_668c6a68d3` | 50.1875 | 54.7500 | 0.5487 | 1448.8000 | 0 | - |
| 48 | `random_search_discovery_seed71_ed41989aee` | 50.1875 | 54.7500 | 0.5487 | 1447.1000 | 0 | - |
| 49 | `amde_v6_full_seed23_9d670a38db` | 51.2500 | 38.5000 | 0.5390 | 1858.5000 | 0 | - |
| 50 | `amde_v6_no_egraph_seed23_b7612b0ea6` | 51.2500 | 38.5000 | 0.5390 | 1865.7000 | 0 | - |
| 51 | `amde_v6_no_motifs_seed37_22f9e93ee5` | 51.3750 | 45.5000 | 0.5378 | 1614.8000 | 0 | - |
| 52 | `optuna_tpe_discovery_seed11_2fb1d598de` | 51.6250 | 56.7500 | 0.5356 | 1405.3000 | 0 | - |
| 53 | `random_search_discovery_seed11_c8575e62e9` | 51.6250 | 56.7500 | 0.5356 | 1384.7000 | 0 | - |
| 54 | `random_search_discovery_seed53_272f9615a2` | 51.6250 | 56.7500 | 0.5356 | 1369.6000 | 0 | - |
| 55 | `optuna_tpe_discovery_seed11_8e6077245d` | 52.3750 | 56.7500 | 0.5287 | 1384.7000 | 0 | - |
| 56 | `amde_v6_no_egraph_seed37_0414c884c5` | 52.6875 | 51.0000 | 0.5258 | 1497.2000 | 0 | - |
| 57 | `optuna_tpe_discovery_seed11_e2965b75d7` | 53.1875 | 55.5000 | 0.5212 | 1374.0000 | 0 | - |
| 58 | `amde_v6_no_behavioral_dedup_seed37_523f63666a` | 55.4375 | 48.5000 | 0.5006 | 1521.0000 | 0 | - |
| 59 | `random_search_discovery_seed53_0ebcf89545` | 56.2500 | 47.5000 | 0.4931 | 1598.7000 | 0 | - |
| 60 | `optuna_tpe_discovery_seed37_6ed6034e14` | 56.4375 | 59.5000 | 0.4914 | 1425.7000 | 0 | - |
| 61 | `optuna_tpe_discovery_seed71_41220de239` | 56.5000 | 57.0000 | 0.4908 | 1398.4000 | 0 | - |
| 62 | `standard_gp_discovery_seed53_eeafd55496` | 57.2500 | 47.5000 | 0.4839 | 1655.5000 | 0 | - |
| 63 | `standard_gp_discovery_seed37_171ae6487f` | 58.5000 | 67.0000 | 0.4725 | 1349.7000 | 0 | - |
| 64 | `baseline_sgd` | 59.3125 | 53.0000 | 0.4650 | 1492.7000 | 0 | - |
| 65 | `random_search_discovery_seed37_481b8bfe9a` | 60.0000 | 53.0000 | 0.4587 | 1645.4000 | 0 | - |
| 66 | `amde_v6_no_egraph_seed37_e54811a544` | 61.3750 | 60.5000 | 0.4461 | 1633.4000 | 0 | - |
| 67 | `optuna_tpe_discovery_seed23_7ffd3a4fbc` | 61.4375 | 64.7500 | 0.4455 | 1335.5000 | 0 | - |
| 68 | `amde_v6_full_seed71_b10738c841` | 62.0000 | 76.0000 | 0.4404 | 1285.5000 | 0 | - |
| 69 | `amde_v6_no_egraph_seed71_074792408c` | 62.0000 | 76.0000 | 0.4404 | 1288.9000 | 0 | - |
| 70 | `random_search_discovery_seed71_59f82f3831` | 62.0000 | 77.0000 | 0.4404 | 1199.0000 | 0 | - |
| 71 | `amde_v6_no_egraph_seed71_e80a96114c` | 62.2500 | 84.5000 | 0.4381 | 1272.1000 | 0 | - |
| 72 | `standard_gp_discovery_seed37_c05ca00566` | 63.1250 | 69.0000 | 0.4300 | 1340.4000 | 0 | - |
| 73 | `standard_gp_discovery_seed71_138427c785` | 63.5000 | 69.0000 | 0.4266 | 1323.0000 | 0 | - |
| 74 | `standard_gp_discovery_seed71_7044e03af0` | 63.5000 | 69.0000 | 0.4266 | 1324.4000 | 0 | - |
| 75 | `standard_gp_discovery_seed71_b7e4e3bea5` | 63.5000 | 69.0000 | 0.4266 | 1325.8000 | 0 | - |
| 76 | `amde_v6_no_egraph_seed37_0d6f4da9fb` | 64.3750 | 56.0000 | 0.4186 | 1618.3000 | 0 | - |
| 77 | `regularized_evolution_discovery_seed71_171ac34f72` | 64.7500 | 73.0000 | 0.4151 | 1266.1000 | 0 | - |
| 78 | `regularized_evolution_discovery_seed71_7ea92f27b3` | 64.7500 | 73.0000 | 0.4151 | 1268.5000 | 0 | - |
| 79 | `regularized_evolution_discovery_seed71_b6623aec56` | 64.7500 | 73.0000 | 0.4151 | 1270.9000 | 0 | - |
| 80 | `regularized_evolution_discovery_seed71_ef48f06fc8` | 64.7500 | 73.0000 | 0.4151 | 1273.3000 | 0 | - |
| 81 | `amde_v6_full_seed71_e74252c705` | 65.9375 | 91.0000 | 0.4042 | 1225.9000 | 0 | - |
| 82 | `random_search_discovery_seed37_bd438e040f` | 67.0000 | 54.0000 | 0.3945 | 1584.1000 | 0 | - |
| 83 | `optuna_tpe_discovery_seed37_0ca899b264` | 67.4375 | 65.5000 | 0.3905 | 1194.6000 | 0 | - |
| 84 | `standard_gp_discovery_seed37_0270bbaee5` | 68.0000 | 83.5000 | 0.3853 | 1176.3000 | 0 | - |
| 85 | `amde_v6_no_behavioral_dedup_seed71_3eadf23ef9` | 68.1875 | 90.0000 | 0.3836 | 1228.8000 | 0 | - |
| 86 | `baseline_momentum` | 69.8750 | 85.5000 | 0.3681 | 1175.5000 | 0 | - |
| 87 | `amde_v6_no_behavioral_dedup_seed37_fa42930af6` | 71.9375 | 91.0000 | 0.3492 | 1198.4000 | 0 | - |
| 88 | `optuna_tpe_discovery_seed37_056e2be3ac` | 73.0625 | 75.0000 | 0.3389 | 1176.4000 | 0 | - |
| 89 | `optuna_tpe_discovery_seed23_2397a665f9` | 74.0625 | 74.5000 | 0.3297 | 1168.8000 | 0 | - |
| 90 | `amde_v6_no_behavioral_dedup_seed71_d34f445be5` | 74.1250 | 79.0000 | 0.3291 | 1265.5000 | 0 | - |
| 91 | `amde_v6_no_motifs_seed53_363ed22890` | 74.5000 | 83.0000 | 0.3257 | 1183.1000 | 0 | - |
| 92 | `amde_v6_full_seed53_864e3a9199` | 76.5000 | 84.0000 | 0.3073 | 1155.8000 | 0 | - |
| 93 | `optuna_tpe_discovery_seed71_b3984a178c` | 76.6875 | 85.5000 | 0.3056 | 1116.7000 | 0 | - |
| 94 | `amde_v6_no_behavioral_dedup_seed37_19c424c89b` | 76.8125 | 88.0000 | 0.3045 | 1218.1000 | 0 | - |
| 95 | `amde_v6_no_behavioral_dedup_seed53_8bb2f1d31d` | 76.8750 | 85.0000 | 0.3039 | 1160.9000 | 0 | - |
| 96 | `amde_v6_no_behavioral_dedup_seed53_92c983d6c5` | 76.8750 | 85.0000 | 0.3039 | 1164.4000 | 0 | - |
| 97 | `regularized_evolution_discovery_seed37_0c070d46f7` | 78.3125 | 94.5000 | 0.2907 | 1150.0000 | 0 | - |
| 98 | `amde_v6_no_egraph_seed53_24275d2481` | 78.3750 | 88.0000 | 0.2901 | 1144.9000 | 0 | - |
| 99 | `amde_v6_full_seed53_fa1b1b33b5` | 79.1250 | 89.0000 | 0.2833 | 1126.3000 | 0 | - |
| 100 | `regularized_evolution_discovery_seed37_be3e58f7ca` | 79.8750 | 94.0000 | 0.2764 | 1080.6000 | 0 | - |
| 101 | `amde_v6_full_seed37_09b6b70f4b` | 80.8750 | 84.5000 | 0.2672 | 1082.2000 | 0 | - |
| 102 | `amde_v6_full_seed37_f9f836415a` | 83.5000 | 88.0000 | 0.2431 | 1024.5000 | 0 | - |
| 103 | `regularized_evolution_discovery_seed37_69fefbd260` | 85.1875 | 101.0000 | 0.2276 | 1099.3000 | 0 | - |
| 104 | `amde_v6_full_seed11_c950dac3f8` | 85.6250 | 99.5000 | 0.2236 | 910.9000 | 0 | - |
| 105 | `amde_v6_full_seed11_abf33f5cc9` | 86.0625 | 100.5000 | 0.2196 | 948.1000 | 0 | - |
| 106 | `amde_v6_no_motifs_seed11_069fedecbe` | 86.4375 | 107.0000 | 0.2162 | 981.2000 | 0 | - |
| 107 | `amde_v6_full_seed71_09d72fe4d0` | 86.8750 | 95.5000 | 0.2122 | 1131.4000 | 0 | - |
| 108 | `amde_v6_no_egraph_seed71_5c5a3e63c7` | 88.0000 | 85.5000 | 0.2018 | 1188.0000 | 0 | - |
| 109 | `amde_v6_no_egraph_seed11_414bcf6def` | 93.6875 | 101.5000 | 0.1497 | 993.5000 | 0 | - |
| 110 | `amde_v6_no_egraph_seed11_5aebb14db3` | 95.8125 | 108.0000 | 0.1302 | 958.3000 | 0 | - |

## Replication Evidence Summary

- **Total Candidates:** `105`
- **Deterministic Repeat Verified (same-host repeat):** `105`
- **Multi-Seed Reproduced (`>=2` seeds):** `105`
- **Subprocess Reproduction Attempted / Passed:** `3` / `3`
- **Independent Runner Verified (`>=1` external host attestation):** `0`
- **Independent Replication Verified (requires Independent Runner):** `0`
- **Independently Validated Novel (Layer 4 signed human review + independent runner):** `0`

## Four-Layer Novelty & Replication Screening

| Candidate ID | Novelty Class | Fresh Referee OOD | Reused Sealed | Multi-Seed | Subprocess Repro | Indep. Runner | Nearest Prior Art | Combined Sim |
|---|---|---:|---:|---|---|---|---|---:|
| `amde_v6_full_seed11_53a0ae4b50` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `amde_v6_full_seed11_abf33f5cc9` | `CANDIDATE_NOVEL` | 0.3149 | 0.2578 | True | False | False | `sgd` | 0.2311 |
| `amde_v6_full_seed11_c950dac3f8` | `CANDIDATE_NOVEL` | 0.3133 | 0.2514 | True | False | False | `sgd` | 0.2064 |
| `amde_v6_full_seed23_23eb6a32cf` | `CANDIDATE_NOVEL` | 0.5688 | 0.6831 | True | False | False | `sign_sgd` | 0.3263 |
| `amde_v6_full_seed23_9d670a38db` | `CANDIDATE_NOVEL` | 0.5692 | 0.6837 | True | False | False | `sign_sgd` | 0.3263 |
| `amde_v6_full_seed23_aa5c032f7c` | `CANDIDATE_NOVEL` | 0.6490 | 0.7149 | True | False | False | `sign_sgd` | 0.2918 |
| `amde_v6_full_seed37_09b6b70f4b` | `CANDIDATE_NOVEL` | 0.3391 | 0.6510 | True | False | False | `nesterov` | 0.3152 |
| `amde_v6_full_seed37_ea7e19a061` | `REDISCOVERY` | 0.6598 | 0.8220 | True | False | False | `sign_sgd` | 1.0000 |
| `amde_v6_full_seed37_f9f836415a` | `CANDIDATE_NOVEL` | 0.3224 | 0.5669 | True | False | False | `sophia_diagonal_clip_ref` | 0.3194 |
| `amde_v6_full_seed53_0b05ae57f9` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `amde_v6_full_seed53_864e3a9199` | `CANDIDATE_NOVEL` | 0.3464 | 0.2279 | True | False | False | `adamw` | 0.1993 |
| `amde_v6_full_seed53_fa1b1b33b5` | `CANDIDATE_NOVEL` | 0.3312 | 0.1936 | True | False | False | `decoupled_sign_wd_ref` | 0.2434 |
| `amde_v6_full_seed71_09d72fe4d0` | `CANDIDATE_NOVEL` | 0.2399 | 0.1927 | True | False | False | `nesterov` | 0.2473 |
| `amde_v6_full_seed71_b10738c841` | `CANDIDATE_NOVEL` | 0.4822 | 0.5435 | True | False | False | `decoupled_sign_wd_ref` | 0.2645 |
| `amde_v6_full_seed71_e74252c705` | `CANDIDATE_NOVEL` | 0.3930 | 0.3252 | True | False | False | `sign_sgd` | 0.2512 |
| `amde_v6_no_behavioral_dedup_seed11_1b2bf1f55a` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `amde_v6_no_behavioral_dedup_seed11_6ed30cd94f` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `amde_v6_no_behavioral_dedup_seed11_a8bb5a41ad` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `amde_v6_no_behavioral_dedup_seed23_2f023353f2` | `CANDIDATE_NOVEL` | 0.6603 | 0.8284 | True | False | False | `sign_sgd` | 0.3713 |
| `amde_v6_no_behavioral_dedup_seed37_19c424c89b` | `CANDIDATE_NOVEL` | 0.2771 | 0.2803 | True | False | False | `nesterov` | 0.3711 |
| `amde_v6_no_behavioral_dedup_seed37_523f63666a` | `CANDIDATE_NOVEL` | 0.2720 | 0.4069 | True | False | False | `nesterov` | 0.3976 |
| `amde_v6_no_behavioral_dedup_seed37_fa42930af6` | `CANDIDATE_NOVEL` | 0.2661 | 0.3308 | True | False | False | `nesterov` | 0.3010 |
| `amde_v6_no_behavioral_dedup_seed53_8bb2f1d31d` | `CANDIDATE_NOVEL` | 0.3464 | 0.2267 | True | False | False | `decoupled_sign_wd_ref` | 0.2236 |
| `amde_v6_no_behavioral_dedup_seed53_92c983d6c5` | `CANDIDATE_NOVEL` | 0.3464 | 0.2267 | True | False | False | `decoupled_sign_wd_ref` | 0.2195 |
| `amde_v6_no_behavioral_dedup_seed71_3eadf23ef9` | `CANDIDATE_NOVEL` | 0.3907 | 0.3250 | True | False | False | `lion` | 0.2282 |
| `amde_v6_no_behavioral_dedup_seed71_d34f445be5` | `CANDIDATE_NOVEL` | 0.4527 | 0.4841 | True | False | False | `decoupled_sign_wd_ref` | 0.2598 |
| `amde_v6_no_egraph_seed11_414bcf6def` | `CANDIDATE_NOVEL` | 0.2779 | 0.1866 | True | False | False | `nesterov` | 0.2119 |
| `amde_v6_no_egraph_seed11_5aebb14db3` | `CANDIDATE_NOVEL` | 0.2694 | 0.1760 | True | False | False | `nesterov` | 0.2393 |
| `amde_v6_no_egraph_seed11_bff45bc582` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `amde_v6_no_egraph_seed23_3306b57868` | `CANDIDATE_NOVEL` | 0.6769 | 0.8188 | True | True | False | `sign_sgd` | 0.4052 |
| `amde_v6_no_egraph_seed23_86c22ec7a8` | `CANDIDATE_NOVEL` | 0.6671 | 0.8275 | True | False | False | `sign_sgd` | 0.3496 |
| `amde_v6_no_egraph_seed23_b7612b0ea6` | `CANDIDATE_NOVEL` | 0.5692 | 0.6837 | True | False | False | `sign_sgd` | 0.3263 |
| `amde_v6_no_egraph_seed37_0414c884c5` | `CANDIDATE_NOVEL` | 0.5005 | 0.5790 | True | False | False | `momentum` | 0.2143 |
| `amde_v6_no_egraph_seed37_0d6f4da9fb` | `CANDIDATE_NOVEL` | 0.5482 | 0.7047 | True | False | False | `adafactor_rms_ref` | 0.3340 |
| `amde_v6_no_egraph_seed37_e54811a544` | `CANDIDATE_NOVEL` | 0.6188 | 0.7138 | True | False | False | `adafactor_rms_ref` | 0.2997 |
| `amde_v6_no_egraph_seed53_24275d2481` | `CANDIDATE_NOVEL` | 0.3313 | 0.1950 | True | False | False | `adamw` | 0.1884 |
| `amde_v6_no_egraph_seed53_3afde32156` | `CANDIDATE_NOVEL` | 0.6693 | 0.6298 | True | False | False | `sophia_diagonal_clip_ref` | 0.3012 |
| `amde_v6_no_egraph_seed53_7ab3a7beb6` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `amde_v6_no_egraph_seed71_074792408c` | `CANDIDATE_NOVEL` | 0.4822 | 0.5435 | True | False | False | `decoupled_sign_wd_ref` | 0.2645 |
| `amde_v6_no_egraph_seed71_5c5a3e63c7` | `CANDIDATE_NOVEL` | 0.3441 | 0.4563 | True | False | False | `sgd` | 0.3917 |
| `amde_v6_no_egraph_seed71_e80a96114c` | `CANDIDATE_NOVEL` | 0.4801 | 0.4587 | True | False | False | `rmsprop` | 0.2337 |
| `amde_v6_no_motifs_seed11_069fedecbe` | `CANDIDATE_NOVEL` | 0.3169 | 0.2474 | True | False | False | `sgd` | 0.2047 |
| `amde_v6_no_motifs_seed23_c39259eef4` | `CANDIDATE_NOVEL` | 0.6717 | 0.8263 | True | True | False | `sign_sgd` | 0.3145 |
| `amde_v6_no_motifs_seed37_22f9e93ee5` | `CANDIDATE_NOVEL` | 0.6481 | 0.7005 | True | False | False | `nesterov` | 0.1751 |
| `amde_v6_no_motifs_seed53_363ed22890` | `CANDIDATE_NOVEL` | 0.3465 | 0.2281 | True | False | False | `adamw` | 0.1882 |
| `optuna_tpe_discovery_seed11_2fb1d598de` | `CANDIDATE_NOVEL` | 0.5109 | 0.5898 | True | False | False | `sophia_diagonal_clip_ref` | 0.4728 |
| `optuna_tpe_discovery_seed11_8e6077245d` | `CANDIDATE_NOVEL` | 0.5109 | 0.5897 | True | False | False | `sophia_diagonal_clip_ref` | 0.4749 |
| `optuna_tpe_discovery_seed11_e2965b75d7` | `CANDIDATE_NOVEL` | 0.5108 | 0.5891 | True | False | False | `sophia_diagonal_clip_ref` | 0.4704 |
| `optuna_tpe_discovery_seed23_2397a665f9` | `CANDIDATE_NOVEL` | 0.4699 | 0.5115 | True | False | False | `adafactor_rms_ref` | 0.4816 |
| `optuna_tpe_discovery_seed23_7bcec7f8f2` | `CANDIDATE_NOVEL` | 0.5455 | 0.6347 | True | False | False | `adafactor_rms_ref` | 0.4924 |
| `optuna_tpe_discovery_seed23_7ffd3a4fbc` | `CANDIDATE_NOVEL` | 0.4983 | 0.5421 | True | False | False | `adafactor_rms_ref` | 0.4829 |
| `optuna_tpe_discovery_seed37_056e2be3ac` | `CANDIDATE_NOVEL` | 0.4807 | 0.5217 | True | False | False | `adafactor_rms_ref` | 0.4852 |
| `optuna_tpe_discovery_seed37_0ca899b264` | `CANDIDATE_NOVEL` | 0.4948 | 0.5367 | True | False | False | `adafactor_rms_ref` | 0.4853 |
| `optuna_tpe_discovery_seed37_6ed6034e14` | `CANDIDATE_NOVEL` | 0.5026 | 0.5764 | True | False | False | `decoupled_sign_wd_ref` | 0.4444 |
| `optuna_tpe_discovery_seed53_044c3157e5` | `CANDIDATE_NOVEL` | 0.6090 | 0.8136 | True | False | False | `decoupled_sign_wd_ref` | 0.5433 |
| `optuna_tpe_discovery_seed53_a7156a054b` | `CANDIDATE_NOVEL` | 0.5420 | 0.6499 | True | False | False | `decoupled_sign_wd_ref` | 0.5383 |
| `optuna_tpe_discovery_seed53_e013d6e0ba` | `CANDIDATE_NOVEL` | 0.5456 | 0.6429 | True | False | False | `sophia_diagonal_clip_ref` | 0.4707 |
| `optuna_tpe_discovery_seed71_41220de239` | `CANDIDATE_NOVEL` | 0.5081 | 0.5748 | True | False | False | `adafactor_rms_ref` | 0.4569 |
| `optuna_tpe_discovery_seed71_4ae51baa38` | `CANDIDATE_NOVEL` | 0.5178 | 0.5978 | True | False | False | `adafactor_rms_ref` | 0.5026 |
| `optuna_tpe_discovery_seed71_b3984a178c` | `CANDIDATE_NOVEL` | 0.4269 | 0.3892 | True | False | False | `adafactor_rms_ref` | 0.4799 |
| `random_search_discovery_seed11_bc39bdbd72` | `CANDIDATE_NOVEL` | 0.5184 | 0.6010 | True | False | False | `nesterov` | 0.3269 |
| `random_search_discovery_seed11_c8575e62e9` | `CANDIDATE_NOVEL` | 0.5109 | 0.5898 | True | False | False | `sgd` | 0.4571 |
| `random_search_discovery_seed23_50a27ad56a` | `CANDIDATE_NOVEL` | 0.5101 | 0.5916 | True | False | False | `nesterov` | 0.3076 |
| `random_search_discovery_seed23_f7055665f9` | `CANDIDATE_NOVEL` | 0.5209 | 0.6211 | True | False | False | `nesterov` | 0.2903 |
| `random_search_discovery_seed37_131a5cd18a` | `CANDIDATE_NOVEL` | 0.6717 | 0.7784 | True | True | False | `decoupled_sign_wd_ref` | 0.4145 |
| `random_search_discovery_seed37_481b8bfe9a` | `CANDIDATE_NOVEL` | 0.6409 | 0.8000 | True | False | False | `sophia_diagonal_clip_ref` | 0.3178 |
| `random_search_discovery_seed37_bd438e040f` | `CANDIDATE_NOVEL` | 0.5823 | 0.7136 | True | False | False | `lion` | 0.2340 |
| `random_search_discovery_seed53_0ebcf89545` | `CANDIDATE_NOVEL` | 0.6423 | 0.7390 | True | False | False | `lion` | 0.3155 |
| `random_search_discovery_seed53_21043e9088` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `random_search_discovery_seed53_272f9615a2` | `CANDIDATE_NOVEL` | 0.5109 | 0.5898 | True | False | False | `lion` | 0.3334 |
| `random_search_discovery_seed71_59f82f3831` | `CANDIDATE_NOVEL` | 0.4618 | 0.4330 | True | False | False | `nesterov` | 0.2562 |
| `random_search_discovery_seed71_668c6a68d3` | `CANDIDATE_NOVEL` | 0.5109 | 0.5849 | True | False | False | `sgd` | 0.3043 |
| `random_search_discovery_seed71_ed41989aee` | `CANDIDATE_NOVEL` | 0.5109 | 0.5849 | True | False | False | `lion` | 0.1976 |
| `regularized_evolution_discovery_seed11_07f3a10db1` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `regularized_evolution_discovery_seed11_1908beca2f` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `regularized_evolution_discovery_seed11_1ad181a0d1` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `regularized_evolution_discovery_seed23_033a8464e4` | `CANDIDATE_NOVEL` | 0.5667 | 0.6827 | True | False | False | `sign_sgd` | 0.3202 |
| `regularized_evolution_discovery_seed23_627db95d77` | `CANDIDATE_NOVEL` | 0.5649 | 0.6829 | True | False | False | `sign_sgd` | 0.3156 |
| `regularized_evolution_discovery_seed23_ceb79ce061` | `CANDIDATE_NOVEL` | 0.5667 | 0.6827 | True | False | False | `sign_sgd` | 0.2902 |
| `regularized_evolution_discovery_seed23_d54bc25b27` | `CANDIDATE_NOVEL` | 0.5668 | 0.6823 | True | False | False | `sign_sgd` | 0.2902 |
| `regularized_evolution_discovery_seed37_0c070d46f7` | `CANDIDATE_NOVEL` | 0.3142 | 0.0892 | True | False | False | `decoupled_sign_wd_ref` | 0.2493 |
| `regularized_evolution_discovery_seed37_69fefbd260` | `CANDIDATE_NOVEL` | 0.3120 | 0.0817 | True | False | False | `decoupled_sign_wd_ref` | 0.2474 |
| `regularized_evolution_discovery_seed37_be3e58f7ca` | `CANDIDATE_NOVEL` | 0.3126 | 0.1059 | True | False | False | `adamw` | 0.2573 |
| `regularized_evolution_discovery_seed53_4cd679d94f` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `regularized_evolution_discovery_seed53_9c27abda20` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `regularized_evolution_discovery_seed53_b223e9c601` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `regularized_evolution_discovery_seed53_d34d8b07ca` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `regularized_evolution_discovery_seed71_171ac34f72` | `CANDIDATE_NOVEL` | 0.4793 | 0.5417 | True | False | False | `decoupled_sign_wd_ref` | 0.2376 |
| `regularized_evolution_discovery_seed71_7ea92f27b3` | `CANDIDATE_NOVEL` | 0.4793 | 0.5417 | True | False | False | `decoupled_sign_wd_ref` | 0.2880 |
| `regularized_evolution_discovery_seed71_b6623aec56` | `CANDIDATE_NOVEL` | 0.4793 | 0.5417 | True | False | False | `decoupled_sign_wd_ref` | 0.2376 |
| `regularized_evolution_discovery_seed71_ef48f06fc8` | `CANDIDATE_NOVEL` | 0.4793 | 0.5417 | True | False | False | `decoupled_sign_wd_ref` | 0.2571 |
| `standard_gp_discovery_seed11_5f1d63024d` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `standard_gp_discovery_seed11_c9d4e4b1b7` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `standard_gp_discovery_seed23_2f49b4ec6d` | `CANDIDATE_NOVEL` | 0.6691 | 0.7245 | True | False | False | `sign_sgd` | 0.3790 |
| `standard_gp_discovery_seed23_726e81d46e` | `CANDIDATE_NOVEL` | 0.6687 | 0.7227 | True | False | False | `sign_sgd` | 0.3263 |
| `standard_gp_discovery_seed23_adaaabd712` | `CANDIDATE_NOVEL` | 0.6691 | 0.7245 | True | False | False | `sign_sgd` | 0.3836 |
| `standard_gp_discovery_seed37_0270bbaee5` | `CANDIDATE_NOVEL` | 0.3608 | 0.2494 | True | False | False | `decoupled_sign_wd_ref` | 0.2237 |
| `standard_gp_discovery_seed37_171ae6487f` | `CANDIDATE_NOVEL` | 0.4757 | 0.3557 | True | False | False | `decoupled_sign_wd_ref` | 0.2156 |
| `standard_gp_discovery_seed37_c05ca00566` | `CANDIDATE_NOVEL` | 0.4917 | 0.6151 | True | False | False | `decoupled_sign_wd_ref` | 0.2182 |
| `standard_gp_discovery_seed53_03450b9276` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `standard_gp_discovery_seed53_ce9779042e` | `REDISCOVERY` | 0.6598 | 0.8214 | True | False | False | `sign_sgd` | 1.0000 |
| `standard_gp_discovery_seed53_eeafd55496` | `CANDIDATE_NOVEL` | 0.6523 | 0.8222 | True | False | False | `lion` | 0.3267 |
| `standard_gp_discovery_seed71_138427c785` | `CANDIDATE_NOVEL` | 0.4795 | 0.5423 | True | False | False | `momentum` | 0.2165 |
| `standard_gp_discovery_seed71_7044e03af0` | `CANDIDATE_NOVEL` | 0.4795 | 0.5423 | True | False | False | `sophia_diagonal_clip_ref` | 0.2305 |
| `standard_gp_discovery_seed71_b7e4e3bea5` | `CANDIDATE_NOVEL` | 0.4795 | 0.5423 | True | False | False | `momentum` | 0.2165 |
