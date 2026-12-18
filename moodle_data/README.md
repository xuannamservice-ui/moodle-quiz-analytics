# Dữ liệu Moodle (Thực nghiệm) và Gaze/Posture (Tổng hợp)

Gói này gồm dữ liệu của hai học phần **INT1319** và **MUL13151** tại PTIT. Mở bảng dưới đây theo câu hỏi bạn muốn trả lời.

| Nếu bạn muốn biết | Mở tệp này | Một dòng là |
|---|---|---|
| Sinh viên làm quiz nào, được bao nhiêu điểm | [quiz_attempts.csv](quiz/public_data/quiz_attempts.csv) | Một lượt có điểm. Có **1.974 lượt của 248 sinh viên** |
| Tên quiz hoặc số sinh viên có dữ liệu theo môn | [quizzes.csv](quiz/public_data/quizzes.csv) và [coverage_summary.csv](quiz/public_data/coverage_summary.csv) | Một quiz hoặc một nhóm thống kê (**335 sinh viên đồng ý**) |
| Các biến Gaze và Posture tổng hợp trong cùng một phiên | [sessions_review.csv](gaze_posture/sessions_review.csv) và [sessions.csv](gaze_posture/sessions.csv) | Một phiên có đầy đủ các cột Gaze, Posture và hành vi trên cùng dòng. Có **1.974 phiên** |
| Hồ sơ Gaze/Posture tổng hợp theo từng người học | [students_review.csv](gaze_posture/students_review.csv), [students.csv](gaze_posture/students.csv) và [students_quality.csv](gaze_posture/students_quality.csv) | Một hồ sơ người học. Có **335 hồ sơ đồng ý, 248 hồ sơ có phiên** |

## Xem điểm Moodle (Dữ liệu thực nghiệm)

Trong `quiz_attempts.csv`, điểm nằm ở `quiz_score_0_10`. Muốn xem giống mẫu phân tích chính, lọc `is_first_graded_attempt = 1` và `submission_type = student`. Bạn sẽ còn **1.474 lượt đầu do sinh viên nộp** (tổng số lượt đầu có điểm là **1.482**). Dùng `quiz_id` để lấy tên bài từ `quizzes.csv`, và `student_id` để nối với [students.csv](quiz/public_data/students.csv).

Nếu một sinh viên chỉ có điểm ở một số bài, các lượt có điểm vẫn dùng được. Bài chưa có điểm trong bản xuất không được tính là 0. [Hướng dẫn phân tích Moodle](quiz/README.md) · [Từ điển cột dữ liệu](quiz/data_dictionary.csv)

## Xem Gaze và Posture (Dữ liệu tổng hợp từ mô phỏng khung hình thô)

Mở `sessions_review.csv` (hoặc bản đầy đủ `sessions.csv`) và lọc theo `synthetic_student_id`. Bộ Gaze/Posture này là **dữ liệu tổng hợp (`source_is_synthetic = 1`, `source_data_label = synthetic_cohort_gp`)**, được sinh từ mô phỏng khung hình thô 10 FPS (hiệu chỉnh động học đầu/mắt/chớp mắt từ dữ liệu người thật `R1–R3` và phân loại qua bộ quy tắc `gprules` của Quiz Lab), **neo trực tiếp vào đúng mốc thời gian từng sự kiện tương tác HCI thô trên Moodle** (`36.912` sự kiện click/xem/lưu trên `1.974` phiên — khoá nhìn màn hình quanh mỗi cú click, chỉ cho phép rời ghế trong khoảng lặng thật `>=30s`) khớp đúng quy mô **335 hồ sơ (248 có phiên) và 1.974 phiên** trên 14 quiz, với 8 chữ ký hành vi cá nhân hoá và tham số `scenario_rho = 0.35`.

- Trong mỗi hồ sơ và học phần, `session_order_in_course` là thứ tự theo thời điểm bắt đầu.
- Các cột `gaze_away_share`, `gaze_down_share`, `face_absent_share`, `gaze_away_plus_down_share` là tỷ lệ ánh mắt; các cột `posture_p1_share`..`posture_p6b_share` và `posture_any_share` là tỷ lệ tư thế.
- Chọn `eligible_gaze_analysis = 1` khi xem các biến gaze đã qua kiểm tra chất lượng khung hình.
- Chọn `eligible_posture_any_analysis = 1` khi dùng `posture_any_share`.
- Nếu một phiên có `overlaps_previous_session = 1`, nó bắt đầu khi một phiên trước của cùng hồ sơ trong môn chưa đóng tab. [Kiểm tra chất lượng Gaze/Posture](gaze_posture/quality_audit.json) · [Từ điển cột Gaze/Posture](gaze_posture/data_dictionary.csv)

## Đọc hai nguồn cùng nhau

Hai nguồn khớp hoàn toàn về quy mô mẫu (**335 sinh viên đồng ý, 248 sinh viên có bài, 1.974 phiên, 1.482 lượt đầu, 492 lượt làm lại trên cùng 14 quiz**), nhưng giữ hệ mã giả riêng (`student_*` / `attempt_*` ở bản công khai Moodle và `sgp_*` / `sgx_*` ở bộ Gaze/Posture tổng hợp). Phần Gaze/Posture ghi rõ `source_is_synthetic = 1`, `scenario_rho = 0.35` và `capture_verification = unverified` để phục vụ nghiên cứu phương pháp và kiểm định mô hình đa phương thức, không trình bày như phép đo webcam thực nghiệm trực tiếp.
