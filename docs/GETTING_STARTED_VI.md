# Hướng dẫn Bắt đầu Nhanh với AMDE (5 Phút)

Tài liệu này giúp bạn cài đặt, chạy thử nghiệm AutoML đầu tiên trên dữ liệu dạng bảng, kiểm tra sổ cái SHA-256 (`EventLedger`) và thử nghiệm công cụ khám phá thuật toán ký hiệu (`amde.v6`) chỉ trong vài phút trên CPU.

---

## 1. Yêu cầu hệ thống & Cài đặt

- **Python:** `3.10` đến `3.14` (đã kiểm thử trên Ubuntu Linux và Windows).
- **Phần cứng:** CPU tiêu chuẩn (không bắt buộc GPU).

Cài đặt trong môi trường ảo (`venv`):

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

# Cài đặt từ PyPI (bản phát hành ổn định hiện hành) hoặc từ mã nguồn:
pip install amde-automl
# Hoặc từ mã nguồn Git hiện tại:
pip install -e ".[dev]"
```

> Lưu ý: Phiên bản `amde-automl` hỗ trợ cài đặt chuẩn mà không cần Docker hay JVM. Nếu muốn dùng thêm Arena (`YAML`) hoặc công cụ benchmark đầy đủ, cài thêm `pip install "amde-automl[all]"`.

---

## 2. Chạy Quickstart Trong 10 Giây

```bash
python examples/quickstart.py
```

Kịch bản sẽ thực hiện tự động 4 bước:
1. Kiểm tra phần cứng (`HardwareProfile.detect()`).
2. Tải bộ dữ liệu phân loại *Breast Cancer Wisconsin* (`569` mẫu, `30` đặc trưng).
3. Huấn luyện `AMDEClassifier(time_budget=10, random_state=42)` sử dụng Super Learner xếp chồng đa mô hình (`LightGBM`, `XGBoost`, `CatBoost`, `RandomForest`, `MLP`, `Linear`, `KernelSVC`), tính Độ chính xác / F1 / ROC-AUC trên tập kiểm thử và xác minh chuỗi băm SHA-256 trong `EventLedger`.
4. Chạy thử bộ khám phá thuật toán tối ưu `SE_QDM_Engine` (`budget=12`, `seed=11`) và in công thức cập nhật `AlgIR` tìm được cùng mã băm cấu trúc.

---

## 3. Đoạn mã Python Tối thiểu (`AMDEClassifier`)

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from amde import AMDEClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)

clf = AMDEClassifier(time_budget=15, random_state=42, ledger_path="amde_ledger.sqlite3")
clf.fit(X_train, y_train)

print("Accuracy:", clf.score(X_test, y_test))
print("Ledger SHA-256:", clf.ledger_sha256_)
```

---

## 4. Các lệnh CLI hữu ích

```bash
amde doctor              # Kiểm tra môi trường v5
amde-v6 demo --budget 12 # Thử nghiệm khám phá quy tắc tối ưu v6
amde-arena doctor        # Kiểm tra bộ đánh giá Championship Arena
```

**Giới hạn hiện tại cần lưu ý:** `AMDEClassifier` hiện chỉ hỗ trợ bài toán **phân loại (classification)**, chưa hỗ trợ hồi quy (regression). Xem đánh giá trung thực so với AutoGluon và FLAML tại [`docs/launch/BENCHMARK_TRANSPARENCY.md`](launch/BENCHMARK_TRANSPARENCY.md).
