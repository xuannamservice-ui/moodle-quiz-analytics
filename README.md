# Moodle Quiz Analytics

Bộ dữ liệu của hai học phần INT1319 và MUL13151 tại PTIT nằm trong `moodle_data`. [Bắt đầu với hướng dẫn sử dụng dữ liệu](moodle_data/README.md).

- [Lượt làm Moodle](moodle_data/quiz/public_data/quiz_attempts.csv) có 1.974 lượt có điểm của 248 sinh viên. Xem [hướng dẫn sử dụng](moodle_data/quiz/README.md), [độ phủ](moodle_data/quiz/public_data/coverage_summary.csv) và [kết quả phân tích](moodle_data/quiz/analysis_results.json).
- [Bảng phiên Gaze/Posture](moodle_data/gaze_posture/sessions_review.csv) có cả biến gaze và posture trên cùng dòng cho 2.316 phiên. Xem [kiểm tra chất lượng](moodle_data/gaze_posture/quality_audit.json) và [rà soát theo sinh viên](moodle_data/gaze_posture/students_quality.csv).

Hai nguồn dùng cùng danh mục quiz và giữ mã sinh viên, mã phiên riêng. Metadata Gaze/Posture lưu nhãn nguồn và trạng thái chưa xác minh phép đo webcam theo từng phiên. Hiện chưa có khóa đối chiếu để ghép một dòng Gaze/Posture với một lượt làm Moodle.

Các script và dashboard cũ ở gốc dùng cấu trúc export và kết quả cục bộ của quy trình trước. Pipeline của bản phát hành nằm trong hai thư mục con của `moodle_data`.
