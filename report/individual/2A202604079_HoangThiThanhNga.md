# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Hoàng Thị Thanh Nga
- **MSSV:** 2A202604079
- **Repo:** [K5-L3B-Track3-Day18-HoangThiThanhNga-2A202604079-MemorySystems4Agent](https://github.com/Ngahoang2005/K5-L3B-Track3-Day18-HoangThiThanhNga-2A202604079-MemorySystems4Agent)
- **Commit:** Code đã chạy để sinh log và bảng benchmark là commit `5c65be5` (`lab/src`, `lab/tests` không đổi sau commit này).
- **Môi trường:** Windows, Python 3.12.10, `.venv`, chế độ offline.
- **Lệnh kiểm tra:** `python lab/tools/test_lab.py lab/tests/autograder -q`, `python lab/tools/test_lab.py lab/tests/student -q`, `python lab/src/benchmark.py`.

## Thiết kế CP1–CP3

### CP1 — Hồ sơ, fact và compact

`estimate_tokens()` dùng chung cho hai agent, trả 0 với chuỗi rỗng và ước lượng token từ độ dài chuỗi. `UserProfileStore` ánh xạ từng user tới `profiles/<user_id>/User.md`; ID được kiểm tra và đường dẫn sau `resolve()` phải còn bên trong thư mục gốc. Hồ sơ lưu các field như tên, nơi ở, nghề nghiệp, style, sở thích, đồ uống, món ăn và thú cưng.

`extract_profile_updates()` chuẩn hóa và tách câu, bỏ câu hỏi/câu nhiễu rồi trích fact. Khi agent Advanced nhận fact mới cho cùng field, `_reply_offline()` thay dòng field cũ trong hồ sơ. Vì vậy correction như đổi nơi ở có thể thay giá trị cũ. Các matcher dùng danh sách địa danh/nghề và mẫu câu nên không bao phủ mọi cách diễn đạt.

`CompactMemoryManager` giữ các tin gần đây theo `compact_keep_messages`; khi tổng context vượt `compact_threshold_tokens`, tin cũ được đưa vào summary và counter tăng. Threshold là ngưỡng kích hoạt, không phải trần token tuyệt đối.

### CP2 — Baseline

Baseline giữ lịch sử trong RAM theo thread và không ghi `User.md`. Câu hỏi trong thread đã học có thể được trả lời từ lịch sử đó; thread mới không lấy được fact cũ. `token_usage` cộng token user và assistant; `prompt_token_usage` cộng context được xử lý qua các lượt.

### CP3 — Advanced

Advanced ghi fact vào hồ sơ bền vững, nên instance mới và thread mới của cùng user có thể đọc lại. Mỗi lượt tính prompt từ hồ sơ, summary và tin còn trong compact memory; lượt user hiện tại đã nằm trong messages nên không cộng lần thứ hai. Token hội thoại tính message user và câu trả lời assistant. Hồ sơ tách theo user; compact memory tách theo thread.

## Kết quả benchmark CP4

### Standard

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2807 | 12627 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2890 | 20287 | 0.57 | 3.29 | 351 | 0 |

### Stress

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2610 | 21630 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2773 | 8612 | 0.50 | 3.00 | 270 | 11 |

Các bảng trên khớp với `lab/results/benchmark.txt`, được lưu trực tiếp từ stdout của `python lab/src/benchmark.py`, không chỉnh tay. Benchmark được chạy lại lần thứ hai với state sạch và cho output giống hệt từng byte, nên kết quả offline lặp lại được.

### Phạm vi và công thức chỉ số

- **Recall:** chuẩn hóa NFC và `casefold()` trước khi tìm từng chuỗi kỳ vọng trong câu trả lời. Đủ tất cả chuỗi = 1; có một phần = 0.5; không có hoặc danh sách kỳ vọng rỗng = 0.
- **Response quality:** heuristic `0` nếu câu trả lời rỗng; nếu không rỗng, `1 + 4 × recall_points`. Điểm là trung bình trên các câu recall, nằm trong 0–5. Nó đo mức khớp chuỗi và câu trả lời có nội dung, không đánh giá chất lượng ngữ nghĩa.
- **Agent tokens only:** cộng ước lượng token user và assistant cho mọi lượt học và recall; không cộng lại lịch sử cũ.
- **Prompt tokens processed:** cộng context thực sự được tính ở từng lượt, gồm hồ sơ (Advanced), summary, messages còn lại và input hiện tại đúng một lần. Chế độ offline không có system prompt model.
- **Memory growth:** kích thước hồ sơ sau suite trừ trước suite, cộng trên các user trong dataset.
- **Compactions:** tổng counter của các thread huấn luyện và recall.

Runner dùng cùng conversation theo cùng thứ tự cho Baseline và Advanced. Mỗi câu recall được gửi vào thread mới riêng ngay sau conversation; `expected_contains` chỉ được scoring function dùng sau khi agent trả lời. Mỗi suite dùng thư mục state tạm riêng.

## Phân tích và CP5

Ở Standard, Advanced tăng recall lên 0.57 nhưng prompt tokens cao hơn Baseline (20,287 so với 12,627) và tạo 351 byte hồ sơ. Bộ nhớ hồ sơ làm tăng context ở các hội thoại ngắn; extraction chưa nhận đủ mọi fact/cách diễn đạt nên recall vẫn chưa cao.

Ở Stress, Advanced giảm prompt tokens từ 21,630 xuống 8,612, khoảng 60%, với 11 lần compact. Đổi lại, recall là 0.50: summary/profile heuristic giữ một số fact nhưng chưa bảo đảm giữ mọi chi tiết dài. Agent tokens only của Advanced cao hơn Baseline nhẹ ở cả hai suite, do câu trả lời có cấu trúc dài hơn.

Bằng chứng test được cung cấp:

- Autograder: **27 passed**.
- Test cá nhân: **4 passed** sau khi sửa test file-size để không giả định Windows ghi `\n` thành đúng một byte.

Bốn test cá nhân kiểm tra CRUD hồ sơ, compact và giữ recent, recall qua instance/thread mới so với Baseline, và prompt load trên hội thoại dài. Log student hiện có cần được cập nhật bằng lần chạy pass cuối; log cũ trong thư mục có thể còn ghi lần chạy trước thất bại.

Một giới hạn là so khớp substring và bộ extractor dùng danh sách/mẫu câu. Chúng có thể bỏ sót paraphrase hoặc ghi nhận fact không chính xác ngoài các case đã kiểm tra. Compact giảm prompt nhưng có thể bỏ chi tiết không được extractor nhận ra.

## Bonus và tự đánh giá

Không thực hiện bonus confidence threshold, memory decay hoặc live mode. Bằng chứng hiện có cho thấy các nhóm CP1–CP4 và bốn test cá nhân đã chạy pass theo output được cung cấp; đây không phải điểm chính thức. Log `pytest-core.txt`, `pytest-student.txt`, `benchmark.txt` đã lưu trong `lab/results/`; toàn bộ `python lab/tools/test_lab.py -q` pass (51 test) và `check_frozen.py` báo OK 39/39.

## AI, tài liệu tham khảo và khó khăn

ChatGPT/Codex và Claude Code được dùng để hỗ trợ triển khai và giải thích `memory_store.py`, hai agent, benchmark và test cá nhân; đồng thời hỗ trợ phân tích lỗi pytest. Claude Code hỗ trợ setup môi trường, chạy kiểm tra cuối, sinh log benchmark và cập nhật phần bằng chứng trong báo cáo. Người học chạy các lệnh trong môi trường của mình và cung cấp kết quả để kiểm tra lại. Tài liệu tham khảo chính là `docs/contracts.md`, `docs/RUBRIC.md`, `docs/student_guide.md`, `docs/SUBMISSION.md`, scaffold và test autograder được cung cấp trong repo.

Khó khăn đáng chú ý là test file-size phụ thuộc line ending của Windows. Test được đổi sang chuỗi không có newline để kiểm tra byte size nhất quán giữa nền tảng.
