# Hướng dẫn Bắt đầu Nhanh với AMDE (5 Phút)

Tài liệu này giúp bạn cài đặt, chạy thử nghiệm AutoML trên dữ liệu dạng bảng cho cả **phân loại (`AMDEClassifier`)** và **hồi quy (`AMDERegressor`)**, kiểm tra sổ cái băm SHA-256 (`EventLedger`), và thử nghiệm khám phá thuật toán tối ưu (`amde.v6` / `amde.v7` thử nghiệm) chỉ trong vài phút trên CPU (không cần CUDA).

---

## 1. Yêu cầu hệ thống & Cài đặt

- **Python:** `3.10` đến `3.14` (đã kiểm thử trên Ubuntu Linux và Windows).
- **Phần cứng:** CPU tiêu chuẩn (không bắt buộc GPU; runtime đồ họa `wgpu` chạy đa nền tảng không phụ thuộc CUDA).

Cài đặt trong môi trường ảo (`venv`):

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

# Cài đặt từ PyPI (bản phát hành ổn định hiện hành) hoặc từ mã nguồn:
pip install amde-automl
# Hoặc từ mã nguồn Git hiện tại (bao gồm AMDERegressor và amde.v7):
pip install -e ".[dev]"
```

> Lưu ý: Phiên bản `amde-automl` cài đặt chuẩn mà không cần Docker, CUDA hay JVM. Nếu muốn dùng thêm Arena (`YAML`) hoặc công cụ benchmark đầy đủ, cài thêm `pip install "amde-automl[all]"`.

---

## 2. Chạy Quickstart & Notebook Mẫu

```bash
python examples/quickstart.py
```

Notebook tương tác (đã kiểm chạy cục bộ trên CPU; *chạy thực tế trên đám mây Google Colab / Kaggle: `External execution: PENDING`*):
- [`notebooks/AMDE_Colab_Quickstart.ipynb`](../notebooks/AMDE_Colab_Quickstart.ipynb)
- [`notebooks/AMDE_Kaggle_Tabular_Quickstart.ipynb`](../notebooks/AMDE_Kaggle_Tabular_Quickstart.ipynb)

Kịch bản `quickstart.py` tự động thực hiện 4 bước:
1. Kiểm tra phần cứng (`HardwareProfile.detect()`).
2. Tải bộ dữ liệu phân loại *Breast Cancer Wisconsin* (`569` mẫu, `30` đặc trưng).
3. Huấn luyện `AMDEClassifier(time_budget=10, random_state=42)` sử dụng Super Learner xếp chồng đa mô hình (`LightGBM`, `XGBoost`, `CatBoost`, `RandomForest`, `MLP`, `Linear`, `KernelSVC`), tính Độ chính xác / F1 / ROC-AUC trên tập kiểm thử và xác minh chuỗi băm SHA-256 trong `EventLedger`.
4. Chạy thử bộ khám phá thuật toán tối ưu `SE_QDM_Engine` (`budget=12`, `seed=11`) và in công thức cập nhật `AlgIR` tìm được cùng mã băm cấu trúc.

---

## 3. Đoạn mã Python Tối thiểu (`AMDEClassifier` & `AMDERegressor`)

```python
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split
from amde import AMDEClassifier, AMDERegressor

# 1) Phân loại (Classification)
Xc, yc = load_breast_cancer(return_X_y=True)
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, stratify=yc, random_state=42)

clf = AMDEClassifier(time_budget=10, random_state=42, ledger_path="amde_clf.sqlite3")
clf.fit(Xc_tr, yc_tr)
print("Accuracy:", clf.score(Xc_te, yc_te), "| Ledger SHA-256:", clf.ledger_sha256_)

# 2) Hồi quy (Regression - R2 / RMSE)
Xr, yr = load_diabetes(return_X_y=True)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, random_state=42)

reg = AMDERegressor(time_budget=10, random_state=42, ledger_path="amde_reg.sqlite3")
reg.fit(Xr_tr, yr_tr)
print("Regressor R2:", reg.score(Xr_te, yr_te), "| Pareto count:", len(reg.pareto_frontier_))
```

---

## 4. Kiểm tra Sổ cái Ngoại tuyến & Khám phá Thuật toán V7

```python
from pathlib import Path
from amde.ledger import EventLedger, verify_audit_bundle

with EventLedger(Path("amde_clf.sqlite3")) as ledger:
    ledger.export_audit_bundle(Path("audit_bundle"), hmac_key=b"my-audit-key")

ok, status = verify_audit_bundle(Path("audit_bundle"), hmac_key=b"my-audit-key")
print("Audit bundle:", ok, status)
```

> **Phạm vi bảo chứng trung thực:** `EventLedger` phát hiện sửa đổi/xóa/đảo dòng sau khi tạo neo băm (`head_event_hash` hoặc `hmac_key`), **nhưng** không thể chứng minh an ninh hệ điều hành nếu kẻ tấn công toàn quyền kiểm soát máy cục bộ và khóa lưu tại chỗ. `SealedHoldoutTest` và `ConfirmatoryOODGuard` là rào chắn quy trình trong bộ nhớ Python (chống vô ý lộ tập kiểm thử), không phải sandbox phần cứng.

```bash
amde doctor              # Kiểm tra môi trường AutoML
amde-v6 demo --budget 12 # Thử nghiệm khám phá quy tắc tối ưu v6
amde-arena doctor        # Kiểm tra bộ đánh giá Championship Arena
```

Xem đánh giá trung thực so với AutoGluon, FLAML và Optuna tại [`docs/launch/BENCHMARK_TRANSPARENCY.md`](launch/BENCHMARK_TRANSPARENCY.md) và [`docs/v7/HASH_CHAINED_LEDGER_TECHNICAL_ARTICLE.md`](v7/HASH_CHAINED_LEDGER_TECHNICAL_ARTICLE.md).
