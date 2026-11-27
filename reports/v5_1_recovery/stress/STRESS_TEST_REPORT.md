# AMDE v5.1.1 12-Case Stress Test Results

- **Total Cases**: 12
- **Passed**: 12/12
- **Failed**: 0/12

| Case ID | Description | Status | Time (s) | Peak RSS (MB) | Delta RSS (MB) | Details |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `G01` | Standard Heterogeneous (Num + Cat + Missing) | **PASS** | 9.07s | 560.47MB | 358.51MB | Clean execution |
| `G02` | High Cardinality 10K (20k rows, 10k categories) | **PASS** | 10.77s | 585.5MB | 25.03MB | Clean execution |
| `G03` | Extreme Class Imbalance (99.5% vs 0.5%) | **PASS** | 8.39s | 585.5MB | 0.0MB | Clean execution |
| `G04` | Inf and Float64 Max (+/-inf, 1e308, -1e308) | **PASS** | 4.97s | 585.5MB | 0.0MB | Clean execution |
| `G05` | All Missing Columns (100% NaN/None) | **PASS** | 6.27s | 585.5MB | 0.0MB | Clean execution |
| `G06` | Tiny Dataset Small N (N=15, 3 classes) | **PASS** | 6.92s | 585.5MB | 0.0MB | Clean execution |
| `G07` | High Dimensionality Wide (N=100, D=300) | **PASS** | 8.47s | 594.27MB | 8.77MB | Clean execution |
| `G08` | Disjoint Unseen Categories at Inference | **PASS** | 6.3s | 594.27MB | 0.0MB | Clean execution |
| `G09` | Sentinel Collision ('__missing__', 'nan', 'null') | **PASS** | 11.99s | 594.27MB | 0.0MB | Clean execution |
| `G10` | Zero-Variance Constant Features | **PASS** | 7.14s | 599.34MB | 5.07MB | Clean execution |
| `G11` | High Class Count (20 distinct classes) | **PASS** | 13.3s | 640.95MB | 41.61MB | Clean execution |
| `G12` | Mixed Nullable Extension Dtypes (Int64, Float64, boolean) | **PASS** | 11.92s | 640.95MB | 0.0MB | Clean execution |
