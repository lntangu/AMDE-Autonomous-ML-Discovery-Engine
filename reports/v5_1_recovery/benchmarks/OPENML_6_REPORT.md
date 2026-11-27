# AMDE v5.1.1 OpenML-6 Categorical Suite Results

| Dataset | ID | Rows x Cols | System | Status | Weighted F1 | Accuracy | Balanced Acc | Wall Time (s) | Notes |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| credit-g | 31 | 1000x20 | AMDE v5.1.1 | **PASS** | 0.7192 | 0.745 | 0.63214 | 45.58 | mlp |
| credit-g | 31 | 1000x20 | FLAML v2.8.0 | **PASS** | 0.69105 | 0.695 | 0.625 | 60.14 | lgbm |
| diabetes | 37 | 768x8 | AMDE v5.1.1 | **PASS** | 0.71428 | 0.73377 | 0.66296 | 44.93 | mlp |
| diabetes | 37 | 768x8 | FLAML v2.8.0 | **PASS** | 0.75214 | 0.75325 | 0.72481 | 60.08 | xgboost |
| sick | 38 | 3772x29 | AMDE v5.1.1 | **PASS** | 0.98918 | 0.9894 | 0.93337 | 48.85 | catboost |
| sick | 38 | 3772x29 | FLAML v2.8.0 | **PASS** | 0.99596 | 0.99603 | 0.96739 | 60.37 | xgboost |
| vehicle | 54 | 846x18 | AMDE v5.1.1 | **PASS** | 0.84461 | 0.84706 | 0.84738 | 59.46 | linear |
| vehicle | 54 | 846x18 | FLAML v2.8.0 | **PASS** | 0.79352 | 0.79412 | 0.79459 | 60.43 | lgbm |
| blood-transfusion | 1464 | 748x4 | AMDE v5.1.1 | **PASS** | 0.77398 | 0.8 | 0.64035 | 44.06 | tree_ensemble |
| blood-transfusion | 1464 | 748x4 | FLAML v2.8.0 | **PASS** | 0.74903 | 0.78 | 0.60819 | 60.04 | xgboost |
| car | 40975 | 1728x6 | AMDE v5.1.1 | **PASS** | 0.99707 | 0.99711 | 0.98214 | 48.22 | kernel_svc |
| car | 40975 | 1728x6 | FLAML v2.8.0 | **PASS** | 0.99707 | 0.99711 | 0.98214 | 60.51 | lgbm |

> Note: `AutoGluon 1.6.3` is NOT_INSTALLED in this environment and therefore omitted / marked NOT_INSTALLED rather than simulated.
