# Bắt đầu với AMDE V7.1 Stable (`7.1.1`) — Hướng dẫn cho người mới

Tài liệu này giải thích AMDE làm gì, khi nào nên dùng, cách cài đặt AMDE V7.1 Stable (`7.1.1`) và cách chạy ví dụ đầu tiên. Không cần biết Rust, C++, CUDA hay thuật toán tối ưu hóa để chạy AutoML trên dữ liệu dạng bảng.

> **Trạng thái:** V7.1 Stable (`7.1.1`), bản phát hành ổn định kế tiếp sau V7.1.0 (`7.1.0`), V7.0 Alpha (`7.0.0a1`) và V6 Stable (`6.0.0`). Luôn giữ tập dữ liệu kiểm tra độc lập và không tự động dùng đầu ra mô hình cho quyết định an toàn trọng yếu mà thiếu kiểm định domain.

## 1. AMDE dùng để làm gì?

Hãy tưởng tượng mày có một bảng dữ liệu Excel/CSV, mỗi dòng là một mẫu và mỗi cột là một đặc điểm. Mày muốn dự đoán một cột kết quả từ các cột còn lại.

AMDE giúp tự động tìm và đánh giá các cấu hình mô hình học máy cho dữ liệu dạng bảng trong phạm vi ngân sách thời gian hoặc số lần đánh giá mà mày đặt ra.

Có hai dạng bài toán chính:

| Loại bài toán | Đầu ra cần dự đoán | Ví dụ |
|---|---|---|
| **Classification — phân loại** | Một nhãn hoặc nhóm | Phân loại email thành nhóm A/B; phân loại loại hoa. |
| **Regression — hồi quy** | Một con số | Dự đoán giá, sản lượng, nhu cầu hoặc một đại lượng liên tục. |

Ví dụ: mày có dữ liệu về các căn nhà, trong đó các cột là diện tích, số phòng, vị trí… và cột `price` là giá. AMDE có thể tìm một pipeline hồi quy để dự đoán `price` từ những đặc điểm còn lại.

**AMDE không tự biết cột nào là đáp án, không tự thu thập dữ liệu và không đảm bảo dự đoán đúng.** Người dùng vẫn phải xác định đúng bài toán, kiểm tra dữ liệu, giữ lại tập kiểm tra độc lập và xem xét kết quả.

## 2. Cần chuẩn bị gì?

- Windows 10/11 (AMD64) hoặc Linux x86_64 đối với các wheel nhị phân chính thức (`amde-automl==7.1.1` và `amde-v7-native==7.1.1`).
- CPython từ `3.10` đến `3.14`.
- Kết nối Internet để cài gói và các thư viện phụ thuộc trong lần cài đặt đầu tiên.
- Không cần GPU. Không cần CUDA cho đường chạy CPU hoặc native Rust/C99 cốt lõi.

**Ghi chú nền tảng:** Bộ wheel nhị phân kết hợp chính thức tập trung cho Windows AMD64 và Linux x86_64. Đường chạy pure-Python và Rust trên `macos-latest` được kiểm tra qua CI (`v7-rust-acr.yml`), nhưng chưa phát hành bộ wheel kết hợp macOS chính thức.

## 3. Cài đặt AMDE V7.1 Stable (`7.1.1`)

### Cài đặt chuẩn bằng `pip`

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install amde-automl==7.1.1
```

Nếu muốn kích hoạt thêm Rust/PyO3 native runtime (tùy chọn, hoàn toàn không cần CUDA):

```powershell
python -m pip install amde-v7-native==7.1.1
```

Trên Linux / macOS:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install amde-automl==7.1.1
# Tùy chọn cài Rust native (Linux x86_64 wheel):
python -m pip install amde-v7-native==7.1.1
```

Hoặc tải các file wheel chính thức kèm `SHA256` từ trang Releases trên GitHub: <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases>. Nếu cài bằng file wheel tải trực tiếp, hãy chọn đúng phiên bản `7.1.1`, đúng Python và đúng hệ điều hành (không cài wheel Windows trên Linux hoặc ngược lại).

> Nếu PowerShell không cho kích hoạt môi trường, không cần thay đổi chính sách bảo mật của máy. Hãy gọi Python trong môi trường trực tiếp: `.\.venv\Scripts\python.exe -m pip install amde-automl==7.1.1`.

### Kiểm tra cài đặt

```bash
python -c "import amde; print('AMDE version:', amde.__version__)"
python -c "from amde import AMDEClassifier, AMDERegressor; print('API import: OK')"
python -m pip check
```

Nếu lệnh đầu in ra `7.1.1` và lệnh thứ hai báo `API import: OK`, hai estimator cơ bản đã được import thành công. Khi chưa cài `amde-v7-native`, `amde-automl` tự động dùng pure-Python fallback cho các ví dụ cơ bản.

## 4. Chạy ví dụ phân loại đầu tiên

Sao chép đoạn mã sau vào file `first_amde_run.py`:

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from amde import AMDEClassifier

# Tải dataset mẫu được đóng gói cùng scikit-learn.
X, y = load_breast_cancer(return_X_y=True)

# Giữ riêng 25% dữ liệu để kiểm tra cuối cùng.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=42,
)

# Tìm mô hình trong ngân sách giới hạn.
model = AMDEClassifier(
    time_budget=15,
    max_evaluations=12,
    random_state=42,
    use_stacking=False,
    verbose=1,
)
model.fit(X_train, y_train)

# Dự đoán trên phần dữ liệu được giữ riêng.
predictions = model.predict(X_test)
print("Test accuracy:", accuracy_score(y_test, predictions))
print("First five predictions:", predictions[:5])
```

Chạy:

```bash
python first_amde_run.py
```

Đây là ví dụ minh họa API, không phải benchmark chứng minh AMDE thắng mô hình khác. Kết quả phụ thuộc tập dữ liệu, cách chia dữ liệu, phiên bản thư viện và phần cứng.

## 5. Hiểu từng tham số

| Tham số | Ý nghĩa |
|---|---|
| `time_budget=15` | Giới hạn ngân sách tìm kiếm khoảng 15 giây; thời gian thực tế còn phụ thuộc máy và tải hệ thống. |
| `max_evaluations=12` | Giới hạn số cấu hình ứng viên được đánh giá. |
| `random_state=42` | Seed để lần chạy dễ tái lập hơn. |
| `use_stacking=False` | Tắt bước stacking để ví dụ đầu tiên đơn giản hơn. Có thể thử stacking sau. |
| `verbose=1` | Hiển thị thông tin tiến trình nhiều hơn. |

Đừng nhầm `time_budget` với thời gian chắc chắn hoàn thành: một số giai đoạn dọn dẹp hoặc khởi tạo thư viện có thể khiến thời gian thực tế lệch khỏi con số yêu cầu.

## 6. Khi nào dùng hồi quy?

Nếu cột cần dự đoán là con số, dùng `AMDERegressor`:

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from amde import AMDERegressor

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = AMDERegressor(
    time_budget=15,
    max_evaluations=12,
    random_state=42,
    use_stacking=False,
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("MAE:", mean_absolute_error(y_test, predictions))
print("R²:", r2_score(y_test, predictions))
```

MAE càng thấp thường càng tốt. R² càng cao thường càng tốt, nhưng có thể âm nếu mô hình dự đoán rất kém.

## 7. Dùng dữ liệu CSV của mày

Giả sử file `data.csv` có cột kết quả tên `target`:

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from amde import AMDEClassifier

df = pd.read_csv("data.csv")
X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = AMDEClassifier(time_budget=30, max_evaluations=20, random_state=42)
model.fit(X_train, y_train)
print("Held-out test score:", model.score(X_test, y_test))
```

Đổi `target` thành tên cột thật của dữ liệu. Nếu cột đó chứa số đo liên tục, dùng `AMDERegressor`. Không đưa cột đáp án vào `X`, vì điều đó làm rò rỉ đáp án vào đầu vào mô hình.

## 8. Kết quả cho biết điều gì?

- **Prediction:** nhãn hoặc giá trị dự đoán cho từng dòng mới.
- **Accuracy:** tỷ lệ dự đoán đúng trong bài toán phân loại; không đủ để đánh giá mọi bài toán, nhất là khi các lớp mất cân bằng.
- **MAE/RMSE:** độ lớn sai số trong bài toán hồi quy.
- **R²:** thống kê mô tả mức độ phù hợp của dự đoán trong bài toán hồi quy.
- **Evaluation count:** số cấu hình AMDE đã đánh giá.
- **Wall-clock time:** thời gian thực tế tiêu tốn.
- **Pareto frontier:** các ứng viên không bị ứng viên khác vượt trội đồng thời trên các mục tiêu đang xét. Nhiều ứng viên Pareto không tự động có nghĩa là mô hình tốt hơn.
- **Ledger hash:** dấu vết hash để phát hiện thay đổi trong chuỗi sự kiện đã ghi; không phải dịch vụ lưu trữ bất biến từ xa.

Luôn so sánh với một baseline đơn giản, giữ tập test độc lập và ghi lại seed, split, budget, phiên bản thư viện.

## 9. Nếu muốn khám phá optimizer thì sao?

V7 còn có một nhánh nghiên cứu riêng về AlgIR, E-Graph, native runtime và discovery. Đây không phải bước cần thiết để chạy AutoML phân loại/hồi quy. Người mới nên bắt đầu từ `AMDEClassifier` hoặc `AMDERegressor` trước.

Các lệnh chẩn đoán V7 nâng cao:

```bash
amde-v7 --version
amde-v7 info --json
amde-v7 devices --json
amde-v7 discover --help
```

Chỉ chạy discovery khi đã hiểu ngân sách đánh giá, seed, protocol và ý nghĩa của kết quả. Đừng hiểu `devices` có GPU được liệt kê là GPU đã thực hiện thành công workload.

## 10. Những giới hạn cần biết

1. **Không tuyên bố vượt trội tổng quát so với V6 hay công cụ khác:** Các kết quả chỉ có giá trị trong phạm vi tập dữ liệu, seed, ngân sách và protocol cụ thể đã công bố.
2. **Đánh giá OOD chuẩn hóa ở V7.1:** Lỗi rò rỉ learning rate trên OOD ở bản 7.0 Alpha (`omega_confirmatory_v1.json`) đã được khắc phục trong V7.1 bằng cách khóa `fixed_lr` từ validation cho mọi ứng viên và human baseline (`omega_confirmatory_v2_frozen_lr.json`). Kết quả Arena v1.0.0 (`legacy_arena_v1_grid_sweep`) được giữ làm dữ liệu lịch sử, không dùng làm bằng chứng confirmatory OOD khóa validation.
3. **Sealed holdout không phải sandbox:** Đây là cơ chế kiểm soát quy trình trong cùng tiến trình Python, không cô lập mã độc hoặc mã không đáng tin.
4. **Memory limit chỉ mang tính thông tin:** ACR chưa áp đặt giới hạn RAM cứng ở cấp nhân hệ điều hành.
5. **GPU chưa được qualification:** Có thể phát hiện thiết bị tùy chọn (`wgpu`), nhưng chưa có bằng chứng kiểm chứng GPU execution; đường chạy V7 cốt lõi chạy CPU không cần CUDA.
6. **Windows + LightGBM/OpenMP:** Trong một số môi trường, thứ tự nạp runtime có thể khiến LightGBM bị từ chối an toàn. Khi gặp lỗi, khởi động tiến trình Python mới và import AMDE trước thư viện nạp OpenMP xung đột.
7. **Nền tảng phát hành wheel:** Bộ wheel kết hợp chính thức cho V7.1 nhắm tới Windows AMD64 và Linux x86_64, Python 3.10–3.14 (macOS chạy kiểm tra CI trên source/native nhưng chưa phát hành bộ wheel kết hợp chính thức).

## 11. Tài liệu tham khảo và báo lỗi

- [Release Notes V7.1 Stable (`7.1.1`)](releases/AMDE_7.1.1_RELEASE_NOTES.md)
- [Yêu cầu sản phẩm V7.1 Stable](V7_1_STABLE_PRODUCT_REQUIREMENTS.md)
- [GitHub Issues](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/issues)
- [GitHub Releases](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases)

Khi báo lỗi, gửi phiên bản AMDE/Python, hệ điều hành, kiến trúc CPU, tên wheel đã cài, lệnh đã chạy và thông báo lỗi đầy đủ. Không đưa dataset riêng tư, mật khẩu, token hoặc dữ liệu cá nhân lên issue công khai.