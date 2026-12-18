# Moodle Quiz Analytics

Bộ dữ liệu Moodle thực nghiệm của INT1319 và MUL13151 tại PTIT được phát hành dưới dạng bảng theo lượt quiz, theo sinh viên và bảng độ phủ. Bản hiện hành có **1.974 lượt có điểm, 1.482 lượt đầu có điểm, 248 sinh viên có điểm và 14 quiz**.

- [Hướng dẫn sử dụng dữ liệu](moodle_real_data/README.md)
- [Bảng công khai cấp lượt quiz](moodle_real_data/public_data/real_quiz_attempts.csv) và [bảng cấp sinh viên](moodle_real_data/public_data/real_students.csv)
- [Độ phủ dữ liệu](moodle_real_data/public_data/real_coverage_summary.csv) và [kết quả phân tích](moodle_real_data/analysis_results.json)

Mã dựng dữ liệu và phân tích của bản này nằm trong `moodle_real_data/`. Các script và dashboard cũ ở gốc dùng cấu trúc export và kết quả cục bộ của quy trình trước. Khi dùng dashboard cũ, cần các tệp đầu vào được cấp quyền và chạy pipeline cũ để tạo lại dữ liệu cục bộ. Để lấy số liệu của bản phát hành này, dùng hướng dẫn ở trên.

## Gaze và Posture

[moodle_gp](moodle_gp/README.md) gồm các bảng Gaze/Posture đã chuẩn hóa, báo cáo kiểm tra và mã tái lập. Bộ này dùng mã phiên và mã sinh viên riêng. Metadata ghi nhãn nguồn và trạng thái xác minh phép đo từ webcam.
