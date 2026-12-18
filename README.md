# Moodle Quiz Analytics

Bộ dữ liệu của hai học phần INT1319 và MUL13151 tại PTIT nằm trong `moodle_data`. [Bắt đầu với hướng dẫn sử dụng dữ liệu](moodle_data/README.md).

- [Lượt làm Moodle thực nghiệm](moodle_data/quiz/public_data/quiz_attempts.csv) có **1.974 lượt có điểm của 248 sinh viên** (trong **335 sinh viên đồng ý**). Xem [hướng dẫn sử dụng](moodle_data/quiz/README.md), [độ phủ](moodle_data/quiz/public_data/coverage_summary.csv) và [kết quả phân tích](moodle_data/quiz/analysis_results.json).
- [Bảng phiên Gaze/Posture tổng hợp](moodle_data/gaze_posture/sessions_review.csv) (và bản đầy đủ [sessions.csv](moodle_data/gaze_posture/sessions.csv)) sinh từ mô phỏng khung hình thô 10 FPS cá nhân hoá theo hồ sơ hành vi, khớp quy mô **335 hồ sơ (248 có phiên) và 1.974 phiên** (`source_is_synthetic = 1`, `scenario_rho = 0.35`). Xem [kiểm tra chất lượng](moodle_data/gaze_posture/quality_audit.json) và [rà soát theo người học](moodle_data/gaze_posture/students_quality.csv).

Hai nguồn dùng cùng danh mục 14 quiz và giữ hệ mã giả riêng trên bản công khai. Metadata Gaze/Posture ghi rõ nhãn dữ liệu tổng hợp (`synthetic_cohort_gp`, `scenario_rho = 0.35`) phục vụ phân tích và kiểm định phương pháp đa phương thức.

Các script và dashboard ở gốc phục vụ quy trình phân tích cục bộ; pipeline của gói dữ liệu phát hành nằm trong hai thư mục con của `moodle_data`.
