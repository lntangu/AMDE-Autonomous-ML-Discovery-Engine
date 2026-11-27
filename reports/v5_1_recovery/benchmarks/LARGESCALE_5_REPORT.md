# AMDE v5.1.1 Large-Scale 5-Dataset Benchmark Results

| Dataset | ID | Rows x Cols | System | Status | Weighted F1 | Accuracy | Balanced Acc | Wall Time (s) | Notes |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| bank-marketing | 1461 | 45211x16 | AMDE v5.1.1 | **PASS** | 0.90531 | 0.91142 | 0.72723 | 76.66 | xgboost |
| bank-marketing | 1461 | 45211x16 | FLAML v2.8.0 | **PASS** | 0.90374 | 0.90999 | 0.72354 | 120.25 | lgbm |
| eeg-eye-state | 1471 | 14980x14 | AMDE v5.1.1 | **PASS** | 0.95558 | 0.95561 | 0.95462 | 101.11 | lgbm |
| eeg-eye-state | 1471 | 14980x14 | FLAML v2.8.0 | **PASS** | 0.94857 | 0.9486 | 0.94751 | 130.1 | catboost |
| adult | 1590 | 48842x14 | AMDE v5.1.1 | **PASS** | 0.871 | 0.87552 | 0.7977 | 82.68 | xgboost |
| adult | 1590 | 48842x14 | FLAML v2.8.0 | **PASS** | 0.87197 | 0.87624 | 0.80007 | 120.26 | lgbm |
| covertype | 1596 | 581012x54 | AMDE v5.1.1 | **PASS** | 0.92499 | 0.92532 | 0.88685 | 119.23 | xgboost |
| covertype | 1596 | 581012x54 | FLAML v2.8.0 | **PASS** | 0.90472 | 0.90513 | 0.86105 | 442.76 | catboost |
| MiniBooNE | 41150 | 130064x50 | AMDE v5.1.1 | **PASS** | 0.94543 | 0.94537 | 0.93333 | 100.76 | xgboost |
| MiniBooNE | 41150 | 130064x50 | FLAML v2.8.0 | **PASS** | 0.94881 | 0.94872 | 0.93829 | 134.84 | lgbm |

> Note: `AutoGluon 1.6.3` is NOT_INSTALLED in this environment and therefore omitted / marked NOT_INSTALLED rather than simulated.
