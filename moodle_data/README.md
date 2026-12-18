# Dữ liệu Moodle, Gaze và Posture

Gói này gồm dữ liệu của hai học phần **INT1319** và **MUL13151** tại PTIT. Mở bảng dưới đây theo câu hỏi bạn muốn trả lời.

| Nếu bạn muốn biết | Mở tệp này | Một dòng là |
|---|---|---|
| Sinh viên làm quiz nào, được bao nhiêu điểm | [quiz_attempts.csv](quiz/public_data/quiz_attempts.csv) | Một lượt có điểm. Có **1.974 lượt của 248 sinh viên** |
| Tên quiz hoặc số sinh viên có dữ liệu theo môn | [quizzes.csv](quiz/public_data/quizzes.csv) và [coverage_summary.csv](quiz/public_data/coverage_summary.csv) | Một quiz hoặc một nhóm thống kê |
| Các biến Gaze và Posture trong cùng một phiên | [sessions_review.csv](gaze_posture/sessions_review.csv) | Một phiên có các cột Gaze và Posture trên cùng dòng. Có **2.316 phiên** |
| Số phiên của từng hồ sơ Gaze/Posture và các dấu hiệu cần rà | [students_review.csv](gaze_posture/students_review.csv) và [students_quality.csv](gaze_posture/students_quality.csv) | Một hồ sơ. Có **413 hồ sơ, 290 hồ sơ có phiên** |

## Xem điểm Moodle

Trong `quiz_attempts.csv`, điểm nằm ở `quiz_score_0_10`. Muốn xem giống mẫu phân tích chính, lọc `is_first_graded_attempt = 1` và `submission_type = student`. Bạn sẽ còn **1.474 lượt đầu do sinh viên nộp**. Dùng `quiz_id` để lấy tên bài từ `quizzes.csv`, và `student_id` để nối với [students.csv](quiz/public_data/students.csv).

Nếu một sinh viên chỉ có điểm ở một số bài, các lượt có điểm vẫn dùng được. Bài chưa có điểm trong bản xuất không được tính là 0. [Hướng dẫn phân tích Moodle](quiz/README.md) · [Từ điển cột dữ liệu](quiz/data_dictionary.csv)

## Xem Gaze và Posture

Mở `sessions_review.csv` và lọc theo `simulated_student_id`. Trong mỗi hồ sơ, `session_order_in_course` là thứ tự theo thời điểm bắt đầu. Các cột `gaze_away_share` và `gaze_down_share` là tỷ lệ nhìn ra ngoài hoặc nhìn xuống **theo định nghĩa của bảng nguồn**. Các cột `posture_p*_share` là tỷ lệ theo từng cờ tư thế.

- Chọn `eligible_gaze_analysis = 1` khi xem các biến gaze đã qua kiểm tra trong gói.
- Chọn `eligible_posture_any_analysis = 1` khi dùng `posture_any_share`. Ô trống nghĩa là chưa có giá trị đạt kiểm tra.
- Nếu một phiên có `overlaps_previous_session = 1`, nó bắt đầu khi một phiên trước của cùng hồ sơ chưa kết thúc. Dùng cờ này để rà soát. [Kiểm tra chất lượng Gaze/Posture](gaze_posture/quality_audit.json)

## Đọc hai nguồn cùng nhau

Hai nguồn dùng cùng danh mục **14 quiz**. Mã sinh viên và mã phiên thuộc hai hệ khác nhau. Có thể so sánh **thống kê theo quiz**. Để ghép Gaze/Posture với điểm của **từng lượt làm**, cần bảng nối mã phiên Gaze/Posture với mã lượt Moodle. Tệp nguồn Gaze/Posture ghi nhãn `synthetic_cohort_gp`, còn `capture_verification = unverified` ghi trạng thái **chưa xác minh phép đo webcam theo phiên**.
