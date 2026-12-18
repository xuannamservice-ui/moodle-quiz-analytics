# moodle_gp

Hướng dẫn sử dụng và rà soát nguồn gốc của bộ Gaze/Posture.

Hai tệp nguồn ghi `is_synthetic=1` và `data_source=synthetic_cohort_gp`. Toàn bộ phiên ghi `scenario_rho=0.3`. Đây là thông tin xuất xứ đang có trong dữ liệu. Mã sinh viên và phiên mô phỏng ghép được với nhau. Không mã nào ghép được với các lượt Moodle thực nghiệm. Cùng mã quiz chỉ cho thấy cả hai bộ dùng chung danh mục quiz.

Tài liệu cũ đề cập đến dữ liệu webcam trong một bản nghiên cứu trước và tới người cung cấp dữ liệu hiệu chỉnh chuyển động đầu/mắt. Tài liệu cũng ghi rằng khung hình và mã trích xuất của bản trước không có trong gói. Với hai CSV hiện có, chưa xác minh được Gaze/Posture trong từng phiên là đầu ra trực tiếp của camera sinh viên hay giá trị được tạo và hiệu chỉnh từ nguồn đó. `capture_verification=unverified` ghi trạng thái xác minh của lần rà soát. `source_is_synthetic` và `source_data_label` lưu nhãn trong tệp nguồn.

Trong gói này, Position được hiểu theo tên và từ điển nguồn là **Posture**. Nó gồm các cờ như cúi đầu, xoay đầu, nghiêng và ngả người. Tư liệu nguồn chưa cung cấp video, chuỗi tọa độ, bảng ghép phiên đo, hoặc mô tả đầy đủ cho P4 và P5.

## Tệp và quy tắc sử dụng

- [moodle_gp_sessions_review.csv](moodle_gp_sessions_review.csv) và [moodle_gp_students_review.csv](moodle_gp_students_review.csv) là hai bảng gọn để rà soát riêng Gaze/Posture. Chúng chỉ giữ mã liên kết cục bộ, các tỷ lệ Gaze/Posture, cờ chất lượng và xuất xứ. Điểm quiz, cột LMS, trạng thái ẩn `simulated_truth_*`, `scenario_rho`, cờ webcam cũ và giá trị `P_any` cũ chưa qua kiểm tra nằm ngoài hai bảng này. Hai bảng đầy đủ bên dưới giữ thông tin cần đối chiếu.
- `gaze_away_plus_down_share` trong bản rà soát là tổng hai thành phần `gaze_away_share` và `gaze_down_share` theo công thức của bảng nguồn.
- [moodle_gp_students_clean.csv](moodle_gp_students_clean.csv) có 413 hồ sơ. Có 290 hồ sơ có phiên và 123 hồ sơ không có phiên. Các chỉ số cấp hồ sơ không có phiên được giữ trống.
- [moodle_gp_sessions_clean.csv](moodle_gp_sessions_clean.csv) có 2.316 phiên duy nhất, gồm 1.716 lượt đầu và 600 lượt làm lại. Ghép bằng `simulated_student_id`. Mã Moodle giả lập, timestamp lịch, cờ consent/linkage cũ và mã donor không nằm trong bảng chuẩn hóa.
- [quality_audit.json](quality_audit.json) lưu số lượng, kiểm tra liên kết và các trường hợp bất thường. [build_moodle_gp.py](build_moodle_gp.py) tái tạo các CSV từ hai tệp nguồn được phép sử dụng.

Các biến `gaze_away_share`, `gaze_down_share` và `gaze_away_or_down_share` thuộc bộ mô phỏng. Khi phân tích gaze, lọc `eligible_gaze_analysis == 1`. Có 2.314 phiên đạt cờ chất lượng khung hình trong nguồn và kiểm tra nhất quán gaze, gồm 1.714 lượt đầu.

Các cột `posture_p*_share` là tỷ lệ theo từng cờ. Trong 2.316 phiên, 12 phiên thiếu giá trị của một cờ hoặc của `P_any`. Có 752 phiên đầy đủ mà `P_any` nằm ngoài khoảng từ thành phần lớn nhất đến tổng các thành phần, với dung sai 0,001. Khoảng này chỉ áp dụng nếu các biến có chung mẫu số. Bảng giữ biến gốc ở `posture_any_share_source`, để trống `posture_any_share` ở các phiên có vấn đề và đánh dấu cờ kiểm tra. Có 1.551 phiên đạt cả kiểm tra này và cờ chất lượng nguồn, gồm 1.136 lượt đầu. Muốn báo cáo `P_any` như tỷ lệ hợp các tư thế, cần xác nhận mẫu số và cách sinh cờ.

`simulated_page_revisits_source` lệch với số lượt xem trừ số trang khác nhau ở 1.802 phiên. Bảng cung cấp cả hai và đánh dấu khác biệt. Các cột `simulated_truth_*` là trạng thái ẩn trong kịch bản mô phỏng và không đại diện cho quan sát camera.

Để xác thực dữ liệu Gaze/Posture thu thực tế, cần bảng nguồn hoặc mô tả quá trình thu, định nghĩa biến và một khóa ghép từ phiên đo sang phiên quiz. Hai bảng này phù hợp cho kiểm thử phương pháp trong phạm vi kịch bản đã mô phỏng.
