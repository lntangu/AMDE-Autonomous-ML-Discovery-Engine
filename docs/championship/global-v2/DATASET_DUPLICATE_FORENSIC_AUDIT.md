# Dataset Duplicate & Leakage Forensic Audit (62 OpenML Tasks)

**Audit Scope:** All 62 staged OpenML datasets (`32` Stage A + `30` Stage B).  
**Preservation Rule:** Zero rows deleted from upstream OpenML tasks (`content_sha256` digests unchanged).  
**Remediation Principle:** Distinguish legitimate repeated measurements/discretized grid cells from split leakage, and group exact feature signatures (`pd.util.hash_pandas_object`) + strict quantile tie boundaries inside `build_split_indices()` so zero test rows match any training or validation feature vector.

## 1. Executive Forensic Summary
- **Datasets with >=1 identical feature vector (`X` dup rate > 0):** `33 / 62`
- **Datasets with cross-split train/test overlap BEFORE remediation:** `23 / 62`
- **Datasets with cross-split train/test overlap AFTER remediation:** **`0 / 62`**
- **Datasets with cross-split train/val overlap AFTER remediation:** **`1 / 62`**

### Root-Cause Classification of Duplicates
1. **IID Discretized / Categorical / Biological Grids (19 overlapping datasets):** `oml_solar_flare` (85.05% pre-fix), `oml_kegg_directed` (70.83% pre-fix, 7,567 test rows), `oml_phishing_websites` (55.40%), `oml_blood_transfusion` (33.33%), `oml_superconductivity` (32.87%, high conflicting labels from slight stoichiometry differences), `oml_red_wine` (16.56%, 0 conflicting labels), `oml_segment` (14.50%), `oml_cmc` (10.17%), `oml_spambase` (9.66%), `oml_brazilian_houses` (8.42%), `oml_concrete` (4.85%), `oml_protein` (4.34%), `oml_yprop` (1.46%), `oml_banknote_auth` (1.09%), `oml_diamonds` (0.91%), `oml_wilt` (0.62%), `oml_qsar_biodeg` (0.47%), `oml_quake` (0.46%), `oml_pol` (0.27%), `oml_phoneme` (0.09%). Fixed via `StratifiedGroupKFold` / `GroupShuffleSplit` grouped by exact feature-row hash (`stratified_feature_group_disjoint_iid` / `feature_group_disjoint_iid`).
2. **Distribution-Shift Quantile Tie Boundaries (3 overlapping datasets):** `oml_compas_shift` (`age` quantile tie, 10 rows), `oml_cps88wages_shift` (`experience` integer tie, 40 rows), `oml_health_insurance_shift` (`age` integer tie, 15 rows). Fixed by snapping `split_cut` in `build_split_indices()` to a strict inequality boundary (`vals[order[cut - 1]] < vals[order[cut]]`) plus in-domain feature grouping.
3. **Already-Clean Grouped / Temporal Tasks (10 datasets with internal repeats, `0` pre/post test overlap):** `oml_seattlecrime_sector_grp`, `oml_bengaluru_loc_grp`, `oml_click_pred_user_grp`, `oml_bitcoin_heist_temporal`, `oml_bike_sharing_temporal`, `oml_house_sales_temporal`, `oml_credit_default_shift`, `oml_adult_shift`, `oml_house16h_shift`, `oml_cars`.

## 2. Complete Table of All 33 Duplicate-Containing Staged Datasets

| Dataset ID | Stage | Category | Rows | Exact `X` Dup Rows | Exact `(X,y)` Dup Rows | Conflicting `X` Groups (Rows) | Before Test Overlap | After Test Overlap | After Val Overlap | Applied Split Policy |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `oml_kegg_directed` | `stage_b_confirmatory` | `iid_regression` | 53413 | 35592 | 35583 | 8 (46r) | 7567 (70.83%) | **0** | **0** | `feature_group_disjoint_iid` |
| `oml_superconductivity` | `stage_a_screening` | `iid_regression` | 21263 | 6093 | 66 | 2374 (8423r) | 1398 (32.87%) | **0** | **0** | `feature_group_disjoint_iid` |
| `oml_phishing_websites` | `stage_a_screening` | `iid_classification` | 11055 | 5270 | 5206 | 64 (357r) | 1225 (55.4%) | **0** | **0** | `stratified_feature_group_disjoint_iid` |
| `oml_protein` | `stage_b_confirmatory` | `iid_regression` | 45730 | 1756 | 1711 | 38 (88r) | 397 (4.34%) | **0** | **0** | `feature_group_disjoint_iid` |
| `oml_solar_flare` | `stage_b_confirmatory` | `iid_regression` | 1066 | 822 | 716 | 74 (709r) | 182 (85.05%) | **0** | **0** | `feature_group_disjoint_iid` |
| `oml_brazilian_houses` | `stage_a_screening` | `iid_regression` | 10692 | 724 | 360 | 203 (624r) | 180 (8.42%) | **0** | **0** | `feature_group_disjoint_iid` |
| `oml_diamonds` | `stage_a_screening` | `iid_regression` | 53940 | 345 | 146 | 198 (398r) | 98 (0.91%) | **0** | **0** | `feature_group_disjoint_iid` |
| `oml_spambase` | `stage_a_screening` | `iid_classification` | 4601 | 394 | 391 | 3 (6r) | 89 (9.66%) | **0** | **0** | `stratified_feature_group_disjoint_iid` |
| `oml_segment` | `stage_a_screening` | `iid_classification` | 2310 | 268 | 266 | 2 (51r) | 67 (14.5%) | **0** | **0** | `stratified_feature_group_disjoint_iid` |
| `oml_red_wine` | `stage_a_screening` | `iid_regression` | 1599 | 240 | 240 | 0 (0r) | 53 (16.56%) | **0** | **0** | `feature_group_disjoint_iid` |
| `oml_blood_transfusion` | `stage_b_confirmatory` | `iid_classification` | 748 | 246 | 215 | 31 (200r) | 50 (33.33%) | **0** | **0** | `stratified_feature_group_disjoint_iid` |
| `oml_cps88wages_shift` | `stage_a_screening` | `distribution_shift` | 28155 | 21793 | 2128 | 3488 (25272r) | 40 (0.71%) | **0** | **0** | `covariate_shift_quantile` |
| `oml_cmc` | `stage_b_confirmatory` | `iid_classification` | 1473 | 115 | 48 | 62 (140r) | 30 (10.17%) | **0** | **0** | `stratified_feature_group_disjoint_iid` |
| `oml_yprop` | `stage_b_confirmatory` | `iid_regression` | 8885 | 111 | 0 | 104 (215r) | 26 (1.46%) | **0** | **0** | `feature_group_disjoint_iid` |
| `oml_health_insurance_shift` | `stage_b_confirmatory` | `distribution_shift` | 22272 | 1778 | 970 | 664 (1956r) | 15 (0.34%) | **0** | **0** | `covariate_shift_quantile` |
| `oml_compas_shift` | `stage_b_confirmatory` | `distribution_shift` | 4966 | 2783 | 2254 | 529 (2702r) | 10 (1.01%) | **0** | **0** | `covariate_shift_quantile` |
| `oml_concrete` | `stage_a_screening` | `iid_regression` | 1030 | 34 | 25 | 9 (20r) | 10 (4.85%) | **0** | **0** | `feature_group_disjoint_iid` |
| `oml_pol` | `stage_b_confirmatory` | `iid_regression` | 15000 | 42 | 42 | 0 (0r) | 8 (0.27%) | **0** | **0** | `feature_group_disjoint_iid` |
| `oml_wilt` | `stage_b_confirmatory` | `iid_classification` | 4839 | 20 | 20 | 0 (0r) | 6 (0.62%) | **0** | **0** | `stratified_feature_group_disjoint_iid` |
| `oml_banknote_auth` | `stage_b_confirmatory` | `iid_classification` | 1372 | 24 | 24 | 0 (0r) | 3 (1.09%) | **0** | **0** | `stratified_feature_group_disjoint_iid` |
| `oml_quake` | `stage_b_confirmatory` | `iid_regression` | 2178 | 5 | 1 | 4 (8r) | 2 (0.46%) | **0** | **0** | `feature_group_disjoint_iid` |
| `oml_phoneme` | `stage_a_screening` | `iid_classification` | 5404 | 9 | 9 | 0 (0r) | 1 (0.09%) | **0** | **0** | `stratified_feature_group_disjoint_iid` |
| `oml_qsar_biodeg` | `stage_b_confirmatory` | `iid_classification` | 1055 | 3 | 3 | 0 (0r) | 1 (0.47%) | **0** | **0** | `stratified_feature_group_disjoint_iid` |
| `oml_seattlecrime_sector_grp` | `stage_b_confirmatory` | `grouped_generalization` | 52031 | 51600 | 45502 | 385 (51972r) | 0 (0.0%) | **0** | **0** | `group_disjoint` |
| `oml_bengaluru_loc_grp` | `stage_b_confirmatory` | `grouped_generalization` | 13320 | 1950 | 650 | 805 (2456r) | 0 (0.0%) | **0** | **0** | `group_disjoint` |
| `oml_bitcoin_heist_temporal` | `stage_b_confirmatory` | `temporal_generalization` | 24780 | 149 | 139 | 10 (23r) | 0 (0.0%) | **0** | **3** | `temporal_forward` |
| `oml_bike_sharing_temporal` | `stage_a_screening` | `temporal_generalization` | 17379 | 83 | 5 | 78 (157r) | 0 (0.0%) | **0** | **0** | `temporal_forward` |
| `oml_credit_default_shift` | `stage_a_screening` | `distribution_shift` | 13272 | 72 | 47 | 25 (55r) | 0 (0.0%) | **0** | **0** | `covariate_shift_quantile` |
| `oml_adult_shift` | `stage_a_screening` | `distribution_shift` | 48842 | 57 | 52 | 5 (10r) | 0 (0.0%) | **0** | **0** | `covariate_shift_quantile` |
| `oml_click_pred_user_grp` | `stage_b_confirmatory` | `grouped_generalization` | 39948 | 22 | 22 | 0 (0r) | 0 (0.0%) | **0** | **0** | `group_disjoint` |
| `oml_house_sales_temporal` | `stage_a_screening` | `temporal_generalization` | 21613 | 1 | 0 | 1 (2r) | 0 (0.0%) | **0** | **0** | `temporal_forward` |
| `oml_cars` | `stage_b_confirmatory` | `iid_regression` | 804 | 1 | 0 | 1 (2r) | 0 (0.0%) | **0** | **0** | `feature_group_disjoint_iid` |
| `oml_house16h_shift` | `stage_b_confirmatory` | `distribution_shift` | 22784 | 1 | 1 | 0 (0r) | 0 (0.0%) | **0** | **0** | `covariate_shift_quantile` |
