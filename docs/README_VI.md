# AMDE — Công Cụ Khám Phá ML Tự Động (Autonomous ML Discovery Engine)

*[Read in English](../README.md) · [Tài liệu tổng quan](README.md) · [Đặc tả Sản phẩm Chính](product/AMDE_V8_MASTER_PRODUCT_SPECIFICATION.md)*

**Phiên bản phát hành hiện tại: AMDE V8.0.1 (`amde-automl==8.0.1`, Git tag `v8.0.1`)** — **ĐÃ PHÁT HÀNH trên [PyPI](https://pypi.org/project/amde-automl/8.0.1/)** (run [`52724228774`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52724228774), chứng thực PEP 740), [TestPyPI](https://test.pypi.org/project/amde-automl/8.0.1/) (run [`52722783458`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52722783458)), và [GitHub Releases](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v8.0.1) (`20` tệp đã xác minh, `5/5` chữ ký Sigstore không khóa, SHA-256 wheel `53c28668088d18a865c74c5d6065d8eb3b7d658f7785903da25e855f3bb90501`).
**Nguồn gốc & trạng thái chuẩn:** Xem [`RELEASE_STATUS.md`](product/RELEASE_STATUS.md) · [`FAQ nguồn gốc PyPI`](security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md) *(giải thích cảnh báo chuyển workflow `publish-v7-alpha.yml` → `publish-v8-pypi.yml`)* · [`Kiểm toán kiến trúc mô hình`](product/AMDE_MODEL_AND_PROVIDER_ARCHITECTURE_AUDIT.md). **Ứng viên bản vá sắp tới (`amde-automl==8.0.2`, CHƯA gắn tag `v8.0.2` hay phát hành trên PyPI):** [`AMDE_V8_0_2_RELEASE_NOTES.md`](releases/AMDE_V8_0_2_RELEASE_NOTES.md) — gồm các bản sửa `TD-001..TD-005` (`python -m amde_v8`, `roc_auc` gốc, chuẩn hóa mục tiêu `MLPRegressor`, đồng bộ metadata/docstring) và trình kiểm thử cục bộ tùy chọn **ACTN** (`[actn]` / `amde-actn`). Gói `amde-v7-native` (`7.1.1`) chỉ dành cho **V7.1.1** — không phải gói native của V8.
**Giấy phép:** MIT · **Python hỗ trợ:** `3.10–3.14` (`>=3.10,<3.15`) · **Cổng tài liệu:** https://amde-autonomous-ml-discovery-engine.pages.dev/

AMDE là nền tảng **CPU-first, hỗ trợ ngoại tuyến (offline)** cho học máy tự động (`AutoML`), thử nghiệm thích ứng, khám phá thuật toán/primitive, kiểm chứng khoa học và sinh bằng chứng tái lập bằng SHA-256 (`WalEventLedger`, `ArtifactRegistry`, `ExperimentStore`, `ResourceControllerV2`). `AIM ULTRA` là một hệ thống con nghiên cứu độc lập trong kho mã nguồn — không phải toàn bộ sản phẩm AMDE.

---

## Ba phiên bản (Editions) trên một kho mã thống nhất

Wheel gốc `amde-automl` dùng **stdlib-first** (`dependencies = []` — không tự import `numpy`/`sklearn`/`torch` khi khởi động CLI). Chọn gói phụ thuộc theo nhu cầu:

| Phiên bản | Extra (`pyproject.toml`) | Phụ thuộc cài đặt | Lưu ý & giới hạn |
|---|---|---|---|
| **AMDE V8 Classic** | `[v8-classic]` | `numpy>=1.24`, `scikit-learn>=1.3` *(kéo theo `scipy` gián tiếp)*, `psutil>=5.9` | Khám phá bảng CPU-first (`AdaptiveDiscoveryEngine`), CLI `amde-v8`, `6` Domain Packs, nhật ký SHA-256/replay. `0` cảnh báo bảo mật (`2026-12-29`). |
| **AMDE V8 AIM Standalone** | `[v8-aim]` | `psutil>=5.9` | Khám phá khoa học/thuật toán và adapter chỉ-đọc `AimUltraGaAdapter`. `VOI` vẫn **`UNCALIBRATED`**. `0` cảnh báo bảo mật (`2026-12-29`). |
| **AMDE V8 FULL** | `[v8-full]` | `numpy>=1.24`, `scikit-learn>=1.3`, `scipy>=1.10`, `psutil>=5.9` | Kết hợp Classic + AIM + hợp đồng N-D streaming + SciPy L-BFGS-B. Các extra GBDT/vision giữ dạng tùy chọn. `0` cảnh báo bảo mật cho nhóm cốt lõi (`2026-12-29`). |
| **Tương thích V7.1.1** | `[v7-compat]` | Thêm `lightgbm`, `xgboost`, `catboost`, `pandas`, `matplotlib` *(kéo theo `pillow` gián tiếp)* | Dành cho `AMDEClassifier` / `AMDERegressor`. **Lưu ý bảo mật:** chứa `lightgbm==4.7.0` (`CVE-2026-92786`) và `pillow==13.0.0` (`CVE-2026-137940`) chưa có bản vá PyPI (`2026-12-29`). |
| **ACTN (tùy chọn, ứng viên `8.0.2`)** | `[actn]` | `[]` *(thuần stdlib, `0` phụ thuộc bắt buộc)* | Trình chạy kiểm thử & benchmark tổng hợp ưu tiên cục bộ (`amde-actn`). Độc lập hoàn toàn với AMDE Core. |

> **Phân biệt gói cài đặt và hồ sơ thực thi (Runtime Execution Profile):** Các extra `[v8-classic]`, `[v8-aim]`, `[v8-full]`, `[v7-compat]`, `[actn]` chỉ quyết định **thư viện được cài**. Cài đặt `[v8-full]` **không** tự bật chế độ `extreme_performance`. Chính sách chạy của `AdaptiveDiscoveryEngine` được chọn riêng qua `execution_profile`: mặc định `governed_deterministic` (bảo thủ, tắt feature evolution/stacking/GBDT tùy chọn) hoặc tùy chọn `extreme_performance` (`compute_backend="auto"`, `allow_gpu=False`, `pruning_policy="delayed"`, bật tiến hóa đặc trưng, stacking đa tầng và GBDT tùy chọn nếu đã cài — vẫn giữ `verification_policy="strict"` và `require_independent_replay=True`). Chạy CLI bằng `amde-v8 discover --engine adaptive --execution-profile ...` (`python -m amde_v8` chưa có ở `8.0.1` và đã được bổ sung ở ứng viên `8.0.2`). Xem [Tham chiếu API & CLI](api/AMDE_V8_API_AND_CLI_REFERENCE.md#14-installation-extras-vs-runtime-execution-profiles-amde_v8execution_profiles).

---

## Cài đặt nhanh (`amde-automl==8.0.1` từ PyPI)

Luôn nâng cấp `pip` trước (trên Windows Python 3.12, `pip 25.0.1` cảnh báo khi đọc PEP 639). Hướng dẫn cài đặt ngoại tuyến/qua GitHub Release có ghim SHA-256: [GETTING_STARTED_V8.md](GETTING_STARTED_V8.md) · [INSTALL_AND_CLI_GUIDE.md](user-guides/INSTALL_AND_CLI_GUIDE.md). *(Lưu ý: mô tả dài của `8.0.1` trên trang PyPI vẫn giữ nguyên bản `README.md` trước PR #77 vì PyPI không cho ghi đè tệp đã phát hành; mô tả sẽ được làm mới ở bản vá `8.0.2`/`8.1.0` tiếp theo.)*

### Linux / macOS / WSL2 (Bash)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "amde-automl[v8-classic]==8.0.1"
python -m pip check
amde-v8 info --human
amde-v8 doctor
```

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install "amde-automl[v8-classic]==8.0.1"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\amde-v8.exe info --human
.\.venv\Scripts\amde-v8.exe doctor
```

---

## Ví dụ đầu tiên (phân loại & hồi quy, `[v8-classic]`)

```python
import tempfile
from pathlib import Path
from sklearn.datasets import load_diabetes, load_wine
from amde_v8.discovery_engine import AdaptiveDiscoveryEngine

with tempfile.TemporaryDirectory() as td:
    ws = Path(td)
    Xc, yc = load_wine(return_X_y=True)
    rep_c = AdaptiveDiscoveryEngine(ws / "clf").discover_tabular(
        Xc, yc, task="classification", time_budget_s=15.0, seed=42
    )
    print("Wine:", rep_c.verification_status, rep_c.cv_summary.get("selected_oof_log_loss"))

    Xr, yr = load_diabetes(return_X_y=True)
    rep_r = AdaptiveDiscoveryEngine(ws / "reg").discover_tabular(
        Xr, yr, task="regression", time_budget_s=15.0, seed=42
    )
    print("Diabetes:", rep_r.verification_status, rep_r.cv_summary.get("selected_oof_rmse"))
```

Gỡ cài đặt hoặc quay về bản V7.1.1 trên PyPI:

```bash
python -m pip uninstall -y amde-automl
python -m pip install "amde-automl==7.1.1"   # tùy chọn quay về bản PyPI V7.1.1
```

---

## ACTN — Trình kiểm thử cộng đồng ưu tiên cục bộ (ứng viên `8.0.2`)

**ACTN** (`amde_actn`, `0.1.0`, đã hợp nhất vào `main` cho ứng viên `amde-automl==8.0.2` — chưa có trên PyPI `8.0.1`) là công cụ chạy kiểm thử và benchmark **tùy chọn, ưu tiên cục bộ (local-first), hỗ trợ ngoại tuyến (offline)** với **zero phụ thuộc bắt buộc** (`actn = []`, `dependencies = []`). AMDE Core giữ nguyên tính độc lập khi ACTN không được cài, bị tắt hoặc ngoại tuyến.

- **Chạy cục bộ & Quick Test:** `amde-actn quick-test --output actn_quick.json` (hoặc `python -m amde_actn`) thực thi `8` kiểm tra ngoại tuyến về tương thích, kiểm tra đầu vào, ML tổng hợp và tính tái lập.
- **Bộ benchmark tổng hợp xác định:** `7` bộ suite (`benchmark_suite_version = "1.0.0"`, dữ liệu trong bộ nhớ `CC0-1.0`): `quick_test`, `compatibility`, `binary_classification`, `multiclass_classification`, `regression`, `runtime_memory`, `reproducibility`. **Các benchmark tổng hợp này KHÔNG phải kiểm chứng AMLB hay TabArena bên ngoài.**
- **Schema báo cáo JSON (`v1.0.0`):** `src/amde_actn/schemas/actn_report_schema_v1.json` (Draft 2020-12), kiểm tra digest toàn vẹn, từ chối `task_id` trùng lặp, và lưu `reproducibility_metadata.time_budget_s`.
- **Làm sạch dữ liệu & xuất/chia sẻ cục bộ tùy chọn:** Không cần đăng ký tài khoản, không tự động tải lên. Công cụ ẩn đường dẫn, tên người dùng, hostname, email, IP và token; chia sẻ/xuất tệp phải xác nhận tường minh (`amde-actn report sanitize actn_quick.json --preview`, sau đó `--output shareable.json --confirm-local-export`).
- **Xác minh chạy lại độc lập (`verify-rerun`):** Kiểm tra phiên bản suite/tác vụ/AMDE, seed, mọi chỉ số có thể so sánh và digest chuẩn hóa. Khi không truyền `--time-budget-s`, lệnh tự kế thừa `reproducibility_metadata.time_budget_s` trong báo cáo (hoặc mặc định của suite đối với báo cáo cũ) và vẫn tôn trọng `--time-budget-s` do người dùng ghi đè. Lần chạy chưa hoàn tất / `PARTIAL_BUDGET_EXHAUSTED` luôn giữ trung thực là `UNVERIFIED`, không bao giờ đổi nhãn thành `REPRODUCED`.
- **Trình kiểm tra báo cáo trên trình duyệt:** `web/actn.html` đọc JSON cục bộ trong bộ nhớ trình duyệt dưới CSP nghiêm ngặt (**chỉ kiểm tra cấu trúc cơ bản** — không thay thế kiểm chứng đầy đủ hay chạy lại độc lập).
- **Ranh giới rõ ràng:** **Không cần tài khoản · Không tự động tải lên · Chưa triển khai máy chủ điều phối (coordinator) · Không thực thi mã tùy ý từ xa · Không huấn luyện phân tán.**

Tài liệu chi tiết: [`Hướng dẫn ACTN (VI)`](actn/ACTN_GUIDE_VI.md) · [`ACTN Guide (EN)`](actn/ACTN_GUIDE_EN.md) · [`ACTN Report Schema`](actn/ACTN_REPORT_SCHEMA.md).

---

## Tóm tắt kết quả Track-A (`v8.0.0`) & Công bố bắt buộc

- Track-A (`31` tác vụ OpenML × `3` folds × `9` hệ thống = `837` lượt, `827 OK`, `10` lỗi từ `tpot`) kiểm thử **`amde_automl-8.0.0-py3-none-any.whl[v7-compat]`** (`AMDEClassifier` / `AMDERegressor`, thuần Python) — **không** phải `AdaptiveDiscoveryEngine`, **không** phải bảng xếp hạng AMLB/TabArena chính thức, và **không** chứng minh vượt trội phổ quát.
- `binary` `roc_auc`: AMDE `0.9022` (ngang bằng thống kê với cả 8 đối thủ, Holm `p >= 0.3398`); `balanced_accuracy`: vượt `mljar_supervised` và `tpot` sau hiệu chỉnh Holm.
- `multiclass` `log_loss` (`n=7`): không đủ lực thống kê (`p_holm` tối thiểu `0.1250 > 0.05`).
- `regression` `rmse`: bị chi phối bởi `Brazilian_houses`; khi loại tác vụ này (`n=11`), AMDE vượt `sklearn_hgb` và `tpot` nhưng ngang bằng 6 hệ thống còn lại.
- Tái lập `rerun5`: AMDE V8 đạt `2/5` khớp tuyệt đối chỉ số chính và `4/5` trong biên `1%` do độ trôi ngân sách thời gian thực `time_budget` của `EGADAController`.
- **Công bố trung thực khác:** wheel `v8.0.0`/`v8.0.1` là thuần Python (`python_fallback`, chưa kèm Rust `_amde_v75_core`); AMDE **chưa** sở hữu mô hình nền dạng bảng tự huấn luyện (`0` tệp trọng số học sâu trong kho mã); `v8.0.1` Git tag chưa ký GPG/SSH (`5/5` artifact có chữ ký Sigstore và `2/2` tệp PyPI có chứng thực PEP 740); SBOM đầy đủ của `v8.0.1` bỏ sót `packaging` (đã sửa trong bộ sinh SBOM `1.3.0`); **`VOI` chưa hiệu chuẩn (`UNCALIBRATED`)**; **`medical_validity_status: NOT_ESTABLISHED`**.

## Tài liệu liên quan

- [Đặc tả Sản phẩm Chính](product/AMDE_V8_MASTER_PRODUCT_SPECIFICATION.md) · [Tham chiếu API & CLI](api/AMDE_V8_API_AND_CLI_REFERENCE.md) · [Di chuyển từ V7 lên V8](user-guides/V7_TO_V8_MIGRATION_GUIDE.md)
- [Hướng dẫn Phát triển](developer-guides/DEVELOPER_GUIDE.md) · [Phương pháp Benchmark V8](benchmarks/BENCHMARK_METHODOLOGY_V8.md) · [Chính sách Phát hành](governance/RELEASE_POLICY.md)
- [Báo cáo Bảo mật & Chuỗi cung ứng](security/SECURITY_AND_SUPPLY_CHAIN_REPORT.md) · [FAQ nguồn gốc PyPI](security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md) · [Trạng thái Phát hành](product/RELEASE_STATUS.md) · [Phân phối PyPI V8.0.1](product/PYPI_V8_0_1_DISTRIBUTION_AND_READINESS.md) · [Gói Beta bên ngoài (chưa mở)](product/EXTERNAL_BETA_READINESS_PACKAGE.md)
- [Hướng dẫn V7.1.1 tiếng Việt](GETTING_STARTED_VI.md) · [Báo cáo Track-A](../benchmarks/v8_track_a/results/AMDE_V8_INDEPENDENT_AUTOML_BENCHMARK_REPORT.md)
