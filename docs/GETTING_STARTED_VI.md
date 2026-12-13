# Bắt đầu với AMDE V7 Alpha Infinity — Hướng dẫn cho người mới

Tài liệu này giải thích AMDE làm gì, khi nào nên dùng, cách cài bản Alpha và cách chạy ví dụ đầu tiên. Không cần biết Rust, C++, CUDA hay thuật toán tối ưu hóa để thử chức năng AutoML cơ bản.

> **Trạng thái:** V7 Alpha Infinity `7.0.0a1`. Đây là bản thử nghiệm công khai, chưa phải Stable. Không dùng cho quyết định an toàn trọng yếu hoặc dữ liệu mà sai sót có thể gây hậu quả nghiêm trọng.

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

- Máy Windows 10/11 hoặc Linux x86_64 đối với wheel Alpha chính thức.
- CPython từ 3.10 đến 3.14, đúng với wheel đã tải.
- Kết nối Internet để tải gói và các thư viện phụ thuộc trong lần cài đặt đầu tiên.
- Không cần GPU. Không cần CUDA cho đường chạy native V7 cốt lõi.

**Giới hạn nền tảng Alpha:** bộ wheel kết hợp hiện được phát hành cho Windows AMD64 và Linux x86_64. Chưa có wheel kết hợp chính thức cho macOS. V7.1 sẽ phải mở rộng ma trận thiết bị sau khi có CI và cài đặt sạch chứng minh được.

## 3. Tải và cài V7 Alpha

Mở trang phát hành:

<https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v7.0.0a1>

Trong phần Assets, chọn:

1. Một file `amde_automl-7.0.0a1-...whl` khớp hệ điều hành và phiên bản Python của mày. Đây là gói chính.
2. File `amde_v7_native-7.0.0a1-...whl` tương ứng với Windows hoặc Linux nếu muốn cài thêm Rust/PyO3 runtime. Gói này là tùy chọn cho ví dụ classifier/regressor cơ bản.
3. File `AMDE_V7_ALPHA_DISTRIBUTION_SHA256.txt` để đối chiếu checksum nếu cần kiểm tra file tải về.

### Windows PowerShell — ví dụ Python 3.14

Đầu tiên tạo môi trường riêng:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Sau khi tải wheel phù hợp vào thư mục hiện tại:

```powershell
python -m pip install .\amde_automl-7.0.0a1-cp314-cp314-win_amd64.whl
```

Cài Rust native nếu đã tải file tương ứng:

```powershell
python -m pip install .\amde_v7_native-7.0.0a1-cp310-abi3-win_amd64.whl
```

> Nếu PowerShell không cho kích hoạt môi trường, không cần thay đổi chính sách bảo mật của máy. Hãy gọi Python trong môi trường trực tiếp: `.\.venv\Scripts\python.exe -m pip install <đường-dẫn-wheel>`.

### Linux x86_64 — ví dụ Python 3.14

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ./amde_automl-7.0.0a1-cp314-cp314-manylinux1_x86_64.manylinux_2_28_x86_64.manylinux_2_5_x86_64.whl
```

Cài native runtime nếu muốn:

```bash
python -m pip install ./amde_v7_native-7.0.0a1-cp310-abi3-manylinux_2_28_x86_64.whl
```

Tên file trên chỉ là ví dụ cho Python 3.14/Linux x86_64. Hãy dùng đúng file có trong release cho phiên bản Python và nền tảng của mày. Không cài wheel Windows trên Linux hoặc ngược lại.

### Kiểm tra cài đặt

```bash
python -c "import amde; print('AMDE version:', amde.__version__)"
python -c "from amde import AMDEClassifier, AMDERegressor; print('API import: OK')"
python -m pip check
```

Nếu lệnh đầu in ra `7.0.0a1` và lệnh thứ hai báo `API import: OK`, hai estimator cơ bản đã được import thành công.

### Vì sao không hướng dẫn `pip install amde-automl==7.0.0a1`?

Trang PyPI được kiểm tra trong quá trình viết tài liệu vẫn hiển thị bản chính `5.0.0`, trong khi V7 Alpha có wheel đính kèm trên GitHub Release. Vì vậy hướng dẫn này dùng file wheel tải từ GitHub, không giả định rằng phiên bản Alpha đã đồng bộ lên PyPI.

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

1. **Alpha chưa phải Stable:** API có thể thay đổi và còn lỗi chưa phát hiện.
2. **Chưa chứng minh ưu thế so với V6:** không có benchmark V7-vs-V6 đủ điều kiện để khẳng định nhanh hoặc chính xác hơn.
3. **OOD evaluation:** source review đã phát hiện đường đánh giá OOD có thể chọn learning rate từ chính các task OOD thay vì cố định giá trị chọn trên validation. Các điểm OOD từ đường này chỉ nên xem là kết quả thăm dò, không phải ước lượng tổng quát hóa không thiên lệch. V7.1 phải sửa và đánh giá lại.
4. **Sealed holdout không phải sandbox:** đây là chốt quy trình trong cùng tiến trình Python, không cô lập mã độc hoặc mã không đáng tin.
5. **Memory limit chỉ mang tính thông tin:** ACR chưa áp đặt giới hạn RAM cứng ở cấp hệ điều hành.
6. **GPU chưa được qualification:** có thể phát hiện thiết bị trong một số cấu hình, nhưng chưa có bằng chứng đủ để tuyên bố GPU execution đã được kiểm chứng.
7. **Windows + LightGBM/OpenMP:** trong một số môi trường, thứ tự nạp runtime có thể khiến LightGBM bị từ chối an toàn. Khi gặp lỗi, khởi động tiến trình Python mới và import AMDE trước thư viện nạp OpenMP xung đột; gửi lỗi cụ thể lên GitHub Issues.
8. **Nền tảng Alpha có giới hạn:** wheel chính thức hiện tại là Windows AMD64 và Linux x86_64, Python 3.10–3.14; chưa có wheel kết hợp cho macOS.

## 11. V7.1 cần thay đổi điều gì?

V7.1 Stable không chỉ sửa bug. Nó phải giúp người mới cài được trong một lệnh, chạy được ví dụ đầu tiên mà không tự build Rust/C, hiểu output, và dùng được trên nhiều hệ điều hành/kiến trúc có ma trận CI chứng minh. CPU phải là đường chạy mặc định; GPU là tùy chọn, không phải yêu cầu bắt buộc.

Xem [Yêu cầu sản phẩm V7.1 Stable](V7_1_STABLE_PRODUCT_REQUIREMENTS.md) để biết tiêu chí chi tiết.

## 12. Trợ giúp và báo lỗi

- [GitHub Issues](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/issues)
- [V7 Alpha Release](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v7.0.0a1)

Khi báo lỗi, gửi phiên bản AMDE/Python, hệ điều hành, kiến trúc CPU, tên wheel đã cài, lệnh đã chạy và thông báo lỗi đầy đủ. Không đưa dataset riêng tư, mật khẩu, token hoặc dữ liệu cá nhân lên issue công khai.