# ACTN — Mạng Kiểm Thử Cộng Đồng AMDE (Hướng Dẫn Tiếng Việt)

## 1. ACTN là gì

ACTN (`amde_actn`) là công cụ chạy kiểm thử và benchmark **nhẹ, ưu tiên cục bộ (local-first), hỗ trợ ngoại tuyến (offline)** cho AMDE. Người dùng và cộng đồng có thể chạy Quick Test, chạy bộ benchmark tổng hợp chuẩn hóa, phát hiện lỗi cài đặt/tương thích, và tùy chọn xuất báo cáo JSON đã làm sạch để nhóm bảo trì tái lập lỗi.

## 2. ACTN không phải là gì

ACTN **không** phải nền tảng mô hình nền (Foundation Model), **không** phải chợ dữ liệu hay chương trình đóng góp dữ liệu riêng tư, **không** phải mạng điện toán GPU phân tán, **không** có dịch vụ nền chạy thường trực, **không** có bảng xếp hạng người kiểm thử, và **không** tự động mở issue công khai trên GitHub. Chưa có máy chủ điều phối (coordinator) nào được triển khai.

## 3. Cài đặt

ACTN **không** thêm bất kỳ phụ thuộc bắt buộc nào vào AMDE Core (`dependencies = []`). AMDE Core vẫn hoạt động bình thường nếu không cài, tắt, hoặc chạy ngoại tuyến không có ACTN.

```bash
python -m pip install -e ".[v8-classic,actn]"   # đầy đủ kiểm thử ML dạng bảng
python -m pip install -e ".[actn]"              # chỉ runner stdlib & công cụ báo cáo
```

Lệnh CLI: `amde-actn` (hoặc `python -m amde_actn`). Không cần quyền quản trị, tài khoản, GPU hay dịch vụ nền.

## 4. Quick Test

```bash
amde-actn quick-test --output actn_quick.json
```

Chạy 8 kiểm tra nhẹ ngoại tuyến (phiên bản Python, import lười không nạp thư viện ML nặng, `python -m amde_v8 info`/`doctor`, kiểm tra từ chối đầu vào lỗi, phân loại nhị phân/đa lớp/hồi quy tổng hợp và kiểm tra tái lập cùng seed). Không tải dữ liệu, không chạy mạng nơ-ron nặng. Mục tiêu khoảng dưới 2 phút trên CPU thông thường (thời gian thực tế tùy phần cứng).

## 5. Bộ Benchmark Tổng Hợp ACTN

```bash
amde-actn benchmark list
amde-actn benchmark run binary_classification --output actn_bin.json
amde-actn benchmark run multiclass_classification --output actn_multi.json
amde-actn benchmark run regression --output actn_reg.json
amde-actn benchmark run compatibility --output actn_compat.json
amde-actn benchmark run runtime_memory --output actn_rt.json
amde-actn benchmark run reproducibility --output actn_repro.json
```

Toàn bộ tác vụ (`benchmark_suite_version = "1.0.0"`) là **bộ benchmark tổng hợp ACTN** (không phải bảng xếp hạng chuẩn bên ngoài như AMLB/TabArena), dùng dữ liệu tổng hợp xác định trong bộ nhớ (`CC0-1.0`) và tách biệt rõ đúng đắn chức năng, chất lượng dự đoán, thời gian chạy, bộ nhớ và khả năng tái lập.

## 6. Kiểm tra báo cáo & Công cụ bảo trì

```bash
amde-actn report inspect actn_quick.json
amde-actn report validate actn_quick.json
amde-actn report summarize ./reports/
amde-actn report compare run_a.json run_b.json
amde-actn report export-repro actn_quick.json --output repro.json
amde-actn report verify-rerun actn_quick.json --output verify.json
```

Trạng thái `REPRODUCED` chỉ được gán khi chạy lại độc lập **hoàn tất** (`verify-rerun`) kiểm tra đủ phiên bản suite, phiên bản tác vụ, tư cách thành viên suite, phiên bản AMDE, seed và **mọi chỉ số có thể so sánh** (`accuracy`, `balanced_accuracy`, `f1_macro`, `roc_auc`, `log_loss`, `brier`, `ece`, `rmse`, `mae`, `r2` cùng các cờ chính xác); lưu digest bằng chứng chuẩn hóa (`claimed_result_digest`, `rerun_result_digest`, `matched_digest`). Khi bỏ qua `--time-budget-s`, lệnh tự kế thừa `reproducibility_metadata.time_budget_s` trong báo cáo (hoặc `12.0s` cho `quick_test` cũ, `10.0s` cho suite khác) nhưng vẫn tôn trọng `--time-budget-s` chỉ định tường minh. Mọi lần chạy chưa hoàn tất (`PARTIAL_BUDGET_EXHAUSTED` / `INCOMPLETE`) luôn giữ `UNVERIFIED`. Không tự chứng nhận. `summarize` phát hiện tệp trùng/hỏng và không xếp hạng người đóng góp.

## 7. Báo lỗi

Mỗi lỗi lưu `task_id`, `category`, `stage`, `message`, `amde_version`, `actn_runner_version`, `seed` và `sanitized_traceback`. Xuất cấu hình tái lập tối giản bằng `report export-repro`. ACTN không bao giờ tự tạo issue công khai.

## 8. Ranh giới quyền riêng tư

Mặc định: **Chạy cục bộ. Lưu cục bộ. Không tự động tải lên.**
Chỉ thu thập `os_family`, `os_release`, `python_version`, `architecture`, `cpu_count_logical`, nhóm RAM thô (`ram_gb_bucket`) và phiên bản gói ML liên quan. Không thu thập tên người dùng, đường dẫn thư mục nhà, hostname, địa chỉ MAC, số serial thiết bị/USB, mật khẩu, API key, biến môi trường, lịch sử trình duyệt hay dữ liệu riêng tư.

## 9. Đồng ý & Chia sẻ tùy chọn

Không có lệnh upload trong phiên bản MVP này. Xem trước đầy đủ dữ liệu đã ẩn thông tin trước khi xuất:

```bash
amde-actn report sanitize actn_quick.json --preview
amde-actn report sanitize actn_quick.json --output shareable.json --confirm-local-export
```

## 10. Làm sạch dữ liệu (Sanitization)

Tự động che thư mục người dùng (Windows/POSIX/WSL), tên người dùng, hostname, email, địa chỉ MAC/IPv4 (trừ `127.0.0.1`), token GitHub/PyPI/AWS/Google, bearer header và các cặp `password/token/secret/api_key`. Nhật ký che dữ liệu chỉ ghi tên trường, quy tắc và số lượng — không bao giờ lưu giá trị bí mật gốc.

## 11. Quy trình tái lập

1. `amde-actn report validate <file>`
2. `amde-actn report export-repro <file> --output repro.json`
3. `amde-actn report verify-rerun <file>` trong môi trường sạch độc lập
4. So sánh sai lệch bằng `amde-actn report compare`.

## 12. Nền tảng hỗ trợ

Hỗ trợ Python `>=3.10,<3.15` trên Windows, Linux và macOS (xem bằng chứng CI/test thực tế của từng phiên bản để biết nền tảng nào đã được kiểm chứng trực tiếp).

## 13. Giới hạn đã biết

- **Đo bộ nhớ:** `max_observed_memory_mb` là mức quan sát lớn nhất từ lấy mẫu định kỳ `100 ms` (`psutil` RSS nếu có) hoặc `tracemalloc` (chỉ đo Python heap, không đo RSS native). Có thể bỏ sót đỉnh ngắn giữa hai lần lấy mẫu; `os_hard_rss_enforced` luôn là `false`.
- **Ngân sách thời gian & hủy bỏ:** `time_budget_s` truyền cho AMDE, `duration_s` đo sau khi tác vụ xong, timeout cứng chỉ áp dụng cho subprocess kiểm tra tương thích. `SIGINT` đặt cờ hủy hợp tác — tác vụ đang chạy có thể cần kết thúc trước khi dừng và trả mã thoát `130`. Không ép ngắt luồng/mã native tùy ý.
- **Ngữ nghĩa digest & tái lập:** `REPRODUCED` nghĩa là chạy lại độc lập khớp trong chính sách `exact`/`tolerance` — `claimed_result_digest` và `rerun_result_digest` có thể khác nhau khi giá trị lệch nhẹ trong ngưỡng sai số cho phép. Mọi `task_id` trùng lặp bị từ chối và `QUARANTINED` (`matched_digest: null`).
- **An toàn đường dẫn & giới hạn TOCTOU:** Mọi đường dẫn đầu vào/đầu ra từ chối `..` và symlink ở mọi cấp thư mục cha, trung gian hoặc tệp đích trước khi `resolve()` (chỉ ngoại lệ liên kết gốc hệ thống macOS `/var`, `/tmp`, `/etc`). Trên POSIX, `dir_fd` + `O_DIRECTORY | O_NOFOLLOW` giảm nguy cơ TOCTOU; Windows không đảm bảo loại trừ hoàn toàn race condition ở mức nhân hệ điều hành.
- **Trình kiểm tra trên web:** `web/actn.html` chỉ thực hiện **kiểm tra cấu trúc cơ bản** — không thay thế `amde-actn report validate` hay `verify-rerun`.
- Tác vụ giới hạn bởi `time_budget_s` có thể dao động trên máy tải nặng.
- Công bố khoa học giữ nguyên: `medical_validity_status: NOT_ESTABLISHED`, `VOI: INSUFFICIENT_EVIDENCE_UNCALIBRATED`.

## 14. Xử lý sự cố

- Thiếu `numpy`/`scikit-learn`: báo `COMPATIBILITY_ISSUE` kèm hướng dẫn cài `amde-automl[v8-classic]`.
- Mã thoát: `0` = đạt/hợp lệ, `1` = lỗi/một phần/không hợp lệ, `2` = sai cú pháp CLI, `130` = đã hủy.
- Tệp quá `5 MiB`, JSON chứa `NaN`/`Infinity`, symlink hoặc đường dẫn `..` đều bị từ chối an toàn.

## 15. Ranh giới bảo mật

Chỉ thực thi danh sách tác vụ khai báo trong `TASK_REGISTRY`; không chạy mã Python tùy ý từ xa, không shell từ xa, không `pickle`/`eval`, không giải nén archive không tin cậy, không kết nối mạng. Trang `web/actn.html` đọc báo cáo hoàn toàn trong bộ nhớ trình duyệt, giữ nguyên CSP nghiêm ngặt.

## 16. Kiến trúc điều phối tương lai (Chưa triển khai)

`src/amde_actn/coordinator_contract.py` chỉ định nghĩa hợp đồng manifest có ký tên, hạn dùng, chống replay (`nonce`) và allowlist tác vụ cho giai đoạn sau. Ngay cả khi triển khai coordinator, manifest có chữ ký cũng không bao giờ được phép thực thi mã tùy ý.
