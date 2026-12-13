# Công bố AMDE V7 Alpha Infinity

**Phiên bản:** `7.0.0a1`  
**Ngày phát hành:** 12/12/2026  
**Trạng thái:** Alpha / GitHub Pre-release  
**Commit mã nguồn đã merge:** `9340a38d588914171a86f7b437abdaae40192453`

Hôm nay, AMDE công bố **V7 Alpha Infinity** — bản thử nghiệm công khai tiếp theo của Autonomous Machine Learning Discovery Engine.

V7 tiếp tục phát triển nền tảng V6 và bổ sung các đường triển khai Rust/PyO3, các thành phần Rust cho AlgIR và E-Graph, cùng Adaptive Compute Runtime (ACR). Đồng thời, V7 tiếp tục duy trì quy trình AutoML bằng Python cho dữ liệu dạng bảng, với estimator phân loại và hồi quy.

Đây là bản Alpha để cộng đồng đánh giá kiến trúc, thử cài đặt trên những nền tảng có artifact tương ứng và gửi phản hồi kỹ thuật. **Đây không phải bản Stable.** API và hành vi runtime có thể thay đổi. Chúng tôi không tuyên bố V7 đã nhanh hơn, chính xác hơn V6 hoặc các AutoML framework khác, cũng không tuyên bố đã chứng minh được một đột phá khoa học mới.

## Tải bản phát hành

- **Trang phát hành V7 Alpha Infinity:** <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v7.0.0a1>
- **Mã nguồn:** <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine>
- **PR triển khai V7:** <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/pull/21>
- **So sánh V6 và V7:** [`V7_ALPHA_COMPARISON.md`](V7_ALPHA_COMPARISON.md)
- **Hướng dẫn sử dụng tiếng Việt:** [`GETTING_STARTED_VI.md`](GETTING_STARTED_VI.md)
- **Yêu cầu V7.1 Stable:** [`V7_1_STABLE_PRODUCT_REQUIREMENTS.md`](V7_1_STABLE_PRODUCT_REQUIREMENTS.md)

## Những gì có trong V7 Alpha

1. **Tabular AutoML:** `AMDEClassifier` cho phân loại và `AMDERegressor` cho hồi quy. Người dùng cung cấp dữ liệu đầu vào, cột mục tiêu, ngân sách tìm kiếm và seed.
2. **Rust/PyO3 native runtime:** V7 có package Rust native riêng. Đây là package tùy chọn và phải khớp phiên bản với package Python.
3. **AlgIR và E-Graph:** bổ sung triển khai Rust cho một số thao tác biểu diễn và biến đổi biểu thức cập nhật optimizer.
4. **Adaptive Compute Runtime:** cung cấp thông tin năng lực runtime và quyết định điều phối workload. Đây là dữ liệu chẩn đoán/điều phối, không phải cơ chế cô lập tiến trình hay giới hạn RAM cứng.
5. **C99 và Python fallback:** tiếp tục duy trì các đường thực thi đã tồn tại, kèm công việc đóng gói và kiểm tra ranh giới native.

Các điểm trên mô tả tính năng được triển khai, không phải bằng chứng rằng mọi tính năng đã hoạt động đồng nhất trên mọi thiết bị.

## Những gì chưa được chứng minh

- Chưa có benchmark V7-vs-V6 đủ điều kiện chứng minh V7 nhanh hơn.
- Chưa có bằng chứng đủ để tuyên bố V7 đạt độ chính xác cao hơn V6 hoặc đối thủ.
- Có GPU được liệt kê trong ACR không có nghĩa GPU đã chạy workload thành công.
- `memory_limit_mb` hiện là metadata mang tính gợi ý, không phải giới hạn RAM được hệ điều hành áp đặt.
- Hash-chain ledger cung cấp khả năng phát hiện thay đổi dựa trên chuỗi hash cục bộ, không phải lưu trữ bất biến bên ngoài.
- Sealed holdout là một chốt quy trình trong cùng tiến trình Python, không phải sandbox bảo vệ trước mã không đáng tin chạy cùng tiến trình.

## Vấn đề phương pháp luận OOD cần sửa ở V7.1

Kiểm tra mã nguồn sau khi phát hành Alpha phát hiện một vấn đề trong đường đánh giá OOD: evaluator có thể lựa chọn learning rate tốt nhất bằng cách đánh giá chính tập task OOD, thay vì đóng băng learning rate đã chọn từ validation trước khi đánh giá OOD.

Khi dùng chính tập OOD để lựa chọn hyperparameter rồi báo điểm trên tập đó, kết quả có thể bị thiên lệch lạc quan. Vì vậy, các điểm OOD từ đường code bị ảnh hưởng phải được xem là kết quả thăm dò, chưa phải bằng chứng tổng quát hóa không thiên lệch.

V7.1 cần chọn learning rate bằng validation, cố định giá trị đó trước khi mở OOD evaluation, áp dụng quy tắc ở cả Python và Rust, bổ sung regression tests và chạy lại các thí nghiệm bị ảnh hưởng. Đây là một lỗi phương pháp luận cụ thể trong đường đánh giá OOD; không có nghĩa mọi lần huấn luyện AMDE đều vô hiệu.

## Nền tảng cài đặt của Alpha

Artifact hiện tại hướng tới:

- Windows AMD64, CPython 3.10–3.14.
- Linux x86_64, CPython 3.10–3.14.
- Rust/PyO3 wheel riêng cho Windows AMD64 và Linux x86_64.

Hiện chưa có bộ wheel kết hợp chính thức cho macOS. Không cài wheel được build cho hệ điều hành hoặc kiến trúc khác. Mở rộng tương thích Windows/macOS/Linux và x86_64/ARM64 là mục tiêu của V7.1, nhưng chỉ được công bố khi có CI và kiểm tra cài đặt sạch chứng minh.

## Hướng phát triển V7.1 Stable

V7.1 không chỉ là một vòng sửa lỗi. Phiên bản này phải làm AMDE dễ cài, dễ chạy và dễ hiểu hơn:

- Một lệnh cài đặt thông thường cho người dùng CPU.
- Không bắt buộc tự cài Rust, C compiler, CUDA toolkit hoặc GPU để chạy luồng cơ bản khi đã có wheel phù hợp.
- Python fallback hoạt động rõ ràng khi native acceleration không thể tải.
- Quy trình đơn giản cho CSV/DataFrame và ví dụ đầu tiên chạy offline.
- CLI dễ hiểu, log tiến trình, ngân sách compute, báo cáo kết quả và thông báo lỗi có hướng xử lý.
- Ma trận hỗ trợ Windows, Linux, macOS, x86_64 và ARM64 được kiểm thử thực tế.
- GPU là tùy chọn và chỉ được quảng bá khi có test thực thi end-to-end.
- Sửa vấn đề OOD, kiểm tra lại scientific validity, tích hợp subsystem, đóng gói và serialization.

Chúng tôi sẽ không hứa “chạy trên mọi thiết bị”. Tài liệu hỗ trợ chỉ liệt kê những tổ hợp hệ điều hành, kiến trúc, Python và backend đã được tự động kiểm thử và cài đặt sạch.

## Gửi phản hồi

Báo lỗi tại <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/issues> và kèm phiên bản AMDE, Python, hệ điều hành, kiến trúc CPU, wheel đã cài, seed/ngân sách và ví dụ tái hiện tối thiểu.

Không đăng dataset riêng tư, thông tin cá nhân, mật khẩu hoặc access token lên issue công khai.

Cảm ơn những người dùng và nhà nghiên cứu dành thời gian kiểm tra V7 Alpha một cách độc lập, trung thực và có thể tái lập.