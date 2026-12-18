# Hướng dẫn sử dụng dữ liệu Moodle thực nghiệm

Bộ dữ liệu gộp hai học phần **INT1319 và MUL13151 tại PTIT** trong học kỳ 1 năm học 2025–2026. Mẫu có **1.974 lượt quiz có điểm, 1.482 lượt đầu có điểm, 248 sinh viên có điểm và 14 quiz tự động chấm**. Tất cả 1.974 lượt có phản hồi đồng ý đã hoàn tất trong môn tương ứng. Nhóm nghiên cứu xác nhận sinh viên dùng trong phân tích đã đồng ý và phạm vi đồng ý cho phép công bố bảng điểm, hành vi đã mã giả.

Dữ liệu đến từ export Moodle thực tế. Webcam, gaze/posture, khảo sát tự báo cáo và dữ liệu nhân khẩu học không có trong gói nguồn dùng cho bản phát hành này.

## Tệp công khai và cách ghép

| Tệp | Dòng | Mỗi dòng đại diện cho |
|---|---:|---|
| [real_quiz_attempts.csv](public_data/real_quiz_attempts.csv) | 1.974 | Một lượt quiz có điểm, gộp cả hai môn |
| [real_students.csv](public_data/real_students.csv) | 248 | Một sinh viên có ít nhất một lượt có điểm |
| [real_quizzes.csv](public_data/real_quizzes.csv) | 14 | Một quiz tự động chấm trong phạm vi |
| [real_courses.csv](public_data/real_courses.csv) | 2 | Một học phần |
| [real_coverage_summary.csv](public_data/real_coverage_summary.csv) | 3 | Độ phủ theo từng môn và theo sinh viên duy nhất khi gộp |
| [manifest.json](public_data/manifest.json) | — | Số dòng, số cột và SHA-256 sau chuẩn hóa xuống dòng LF |

Dùng `attempt_id` làm khóa chính của bảng lượt làm. Ghép bảng sinh viên bằng `student_id`, bảng quiz bằng `quiz_id`, và bảng học phần bằng `course_code`. CSV dùng UTF-8 có BOM để mở bằng Excel. Cột và đơn vị được mô tả trong [từ điển dữ liệu](data_dictionary.csv).

```python
from pathlib import Path
import pandas as pd

data = Path("public_data")
attempts = pd.read_csv(data / "real_quiz_attempts.csv")
quizzes = pd.read_csv(data / "real_quizzes.csv")
first_student_submissions = attempts.loc[
    attempts["is_first_graded_attempt"].eq(1)
    & attempts["submission_type"].eq("student")
]
by_quiz = first_student_submissions.merge(
    quizzes[["quiz_id", "quiz_title"]], on="quiz_id", validate="many_to_one"
)
print(by_quiz.groupby(["course_code", "quiz_title"])["quiz_score_0_10"].agg(["size", "mean"]))
```

Kết quả của bộ lọc trên có **1.474 lượt đầu do sinh viên nộp từ 242 sinh viên**. Nếu phân tích toàn bộ lượt đầu kể cả lượt tự nộp, chỉ lọc `is_first_graded_attempt == 1`. Cờ lượt đầu được xác định từ thứ tự lượt **hoàn tất và có điểm** trong cùng quiz. Quiz tự động chấm là đơn vị đánh giá trong gói này.

## Ý nghĩa các loại dữ liệu

- **Điểm và lượt làm.** `quiz_score_0_10` là điểm export Moodle đổi về thang 0–10. `submission_type` phân biệt lượt do sinh viên nộp với lượt do hệ thống nộp. Các lượt làm lại nằm trong cùng một bảng. Điểm ở quiz tự chấm khác với điểm tổng kết học phần.
- **Hành vi trong phiên.** Bản công khai dùng nhóm khoảng cho thời lượng hoạt động ước tính, số sự kiện Moodle và số lần quay lại trang. Thời lượng hoạt động là tổng khoảng giữa các sự kiện của sinh viên, giới hạn từng khoảng tối đa 300 giây. Lượt quay lại tính ở cấp **trang**. Cờ chuyển trang cho biết có ít nhất hai lượt xem trang để tính các tỷ lệ điều hướng.
- **Dấu vết trước phiên.** `has_pre_quiz_resource_view` là cờ có ghi nhận lượt mở tài nguyên Page hoặc Forum sau phút đồng ý và trước khi bắt đầu quiz. Giá trị 0 biểu thị đã có cửa sổ quan sát nhưng không ghi nhận lượt mở trong nguồn này. Ô trống biểu thị không có cửa sổ quan sát theo quy tắc, ví dụ bắt đầu trong cùng phút ghi nhận đồng ý. Lượt mở trang video là một sự kiện Moodle; dữ liệu nguồn không đo việc xem hết video.
- **Lịch sử điểm.** `has_prior_first_quiz_grade` cho biết có ít nhất một lượt đầu đủ điều kiện của quiz trước trong cùng môn đã nộp trước khi bắt đầu lượt hiện tại. Bản nghiên cứu cấp chi tiết giữ cả số lượt và điểm lịch sử trung bình. Ô thiếu điểm lịch sử thể hiện chưa có kết quả trước đó trong phạm vi, không quy về 0 điểm.
- **Mã giả và gói nghiên cứu.** Bản công khai dùng mã sinh viên và mã lượt riêng, không chứa ID Moodle, biểu mẫu đồng ý, thời gian lịch tuyệt đối, tuần theo từng lượt hay số đếm hành vi chính xác. Bản cấp chi tiết dùng nội bộ để chạy mô hình giữ phép đo giây và chữ ký hành vi. Vì hai bản có độ chi tiết khác nhau, dùng thống kê tổng hợp có sẵn để đọc kết quả mô hình hoặc chạy lại từ bản nội bộ được phép sử dụng.

## Độ phủ, thiếu dữ liệu và lượt bất thường

| Chỉ tiêu | INT1319 | MUL13151 | Gộp |
|---|---:|---:|---:|
| Sinh viên từng đồng ý trong danh sách của môn | 214 | 130 | 335 sinh viên duy nhất |
| Có ít nhất một điểm quiz tự động chấm và log ghép được | 123 | 128 | 248 sinh viên duy nhất |
| Có đồng ý nhưng chưa có điểm quiz tự động chấm trong phạm vi | 91 | 2 | 87 sinh viên duy nhất |
| Đủ điểm ở tất cả quiz trong phạm vi của môn | 66 | 116 | 182 cặp sinh viên–môn |
| Ô sinh viên–quiz chưa có điểm, chỉ tính người đã có điểm trong môn | 257 | 13 | 270 ô |

Số gộp đếm theo người hoặc theo cặp như ghi trong cột. Một sinh viên có thể học cả hai môn. **87 người không có điểm vẫn có log Moodle ở cấp học phần.** Trong 248 người đã ghép được điểm và log, 5 người không có lượt mở tài nguyên trước quiz được ghi nhận, 12 người chưa có lịch sử điểm lượt đầu, và 5 người chưa có phiên với đủ lượt xem trang để tính chuyển trang. Ở cấp lượt, các số tương ứng là 39 lượt không ghi nhận mở tài nguyên, 265 lượt chưa có lịch sử điểm và 187 lượt chưa đủ chuyển trang. Các nhóm có thể chồng nhau. Không điền điểm 0 vào các ô thiếu và không suy ra mọi quiz đều bắt buộc.

Tất cả 1.482 cặp sinh viên–quiz có điểm trong gradebook đều có export lượt làm tương ứng, khớp điểm tối đa trong 0,02 điểm. Có **9 lượt INT1319 nộp tự động qua Moodle CLI**. Chúng khớp sinh viên bị tác động, quiz, phút bắt đầu và khoảng thời lượng, với sự kiện nộp nằm ở phút kế tiếp so với export. Chúng được giữ để thống kê điểm và lịch sử, đồng thời loại khỏi mẫu chính mô hình hành vi. Trong đó 8 lượt là lượt đầu có điểm. Có 63 lượt chưa hoàn tất và 124 lượt hoàn tất ở quiz chấm tay ngoài phạm vi.

Trong 1.974 lượt có điểm, **109 lượt mở hơn 1 giờ**, 68 lượt hơn 1 ngày và dài nhất khoảng 55,2 ngày. Có **17 lượt mở tối đa 10 giây**, gồm 3 lượt dưới 10 giây đạt điểm 10. Đó là tín hiệu cần kiểm tra cấu hình quiz, quyền làm lại và lịch đóng; thời gian mở dài có thể phản ánh thời gian bỏ tab. Điểm nguồn được giữ nguyên. Phân tích độ nhạy loại các lượt mở trên 1 giờ hoặc có thời lượng hoạt động ước tính dưới 60 giây.

Trong bản nội bộ, mở `real_student_coverage.csv` để lọc theo sinh viên–học phần. Lọc `graded_attempt_count_in_export == 0` để tìm những người chưa có điểm thuộc phạm vi, hoặc lọc các cột `attempts_with_*` để xem thiếu miền dữ liệu nào. Cột `source_student_code` nối về mã giả trong export được cấp quyền. Bảng `real_attempt_review.csv` lập danh sách các lượt tự nộp, cực ngắn hoặc mở trên 1 giờ cho rà soát nội bộ. Hai bảng này chứa thông tin liên kết chi tiết và được lưu ở thư mục nghiên cứu cục bộ.

## Kết quả phân tích

5 fold tách sinh viên, trên 1.474 lượt đầu do sinh viên nộp. RMSE tính theo điểm trên thang 10.

| Mô hình | Gộp | INT1319 | MUL13151 |
|---|---:|---:|---:|
| Chỉ mã quiz | 2,505 | 3,012 | 1,905 |
| Mã quiz và lượt xem tài nguyên trước quiz | 2,508 | 2,962 | 1,910 |
| Mã quiz và 6 đặc trưng toàn phiên | 1,958 | 1,909 | 1,888 |
| Mã quiz, đặc trưng toàn phiên và 11 chữ ký hành vi | 1,848 | 1,721 | 1,872 |

Tín hiệu toàn phiên rõ hơn ở INT1319. Khi giữ riêng đồng thời sinh viên và quiz, R² của mô hình dùng sáu đặc trưng là 0,138 ở INT1319 và −0,549 ở MUL13151. Thông tin trước quiz là bài toán riêng. Ở 1.216 lượt có lịch sử điểm, thêm lượt mở tài nguyên trước quiz vào baseline quiz và điểm lịch sử làm RMSE gộp tăng nhẹ từ 2,022 lên 2,027. Các đặc trưng toàn phiên phù hợp cho phân tích sau phiên; cảnh báo sớm cần một mốc dự báo và phép đánh giá riêng. [Kết quả chi tiết](analysis_results.json) · [Báo cáo kiểm tra chất lượng](quality_audit.json)

## Tái lập từ export được phép sử dụng

Chạy các lệnh dưới đây từ thư mục chứa hướng dẫn này bằng Python 3.11. Thư mục nguồn riêng cần có hai thư mục con `INT1319` và `MUL13151`, mỗi thư mục chứa bảng điểm học phần, bảng điểm từng quiz, log và phản hồi đồng ý theo mẫu export Moodle của dự án. Tệp danh mục quiz là [quiz_catalog.json](quiz_catalog.json). Bản gốc dùng trong lần dựng này thuộc snapshot ghi trong báo cáo chất lượng. Sử dụng lại cùng khóa nội bộ và khóa công khai để tái lập đúng mã và cách chia nhóm.

```powershell
python -m pip install -r requirements.txt
$moodleSource = 'C:\duong-dan-rieng\moodle-exports'
$moodlePrivate = Join-Path $env:LOCALAPPDATA 'ChiHuongData\moodle_real_data'
python build_real_data.py --source $moodleSource --output "$moodlePrivate\dataset" --key-file "$moodlePrivate\pseudonym.key" --audit quality_audit.json
python analyze_real_data.py --data "$moodlePrivate\dataset" --output analysis_results.json
python publish_real_data.py --data "$moodlePrivate\dataset" --audit quality_audit.json --release-key "$moodlePrivate\public_release.key" --output public_data
```

Giữ export Moodle và hai khóa trong thư mục riêng. Công thức mô hình dùng điểm và dấu vết thực nghiệm. Phân tích hiện có hai môn trong một trường và một học kỳ.
