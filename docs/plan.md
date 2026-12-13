# Kế hoạch triển khai và phân công nhóm 3 người

Trạng thái: bộ khung thiết kế đã chuẩn bị; thuật toán và thực nghiệm chưa triển khai.
Điền tên thật vào bảng dưới trước khi chia việc. Không có timeline cố định.

## 1. Cách bắt đầu

1. Cả nhóm đọc [thiết kế](design.md) và [contract](contracts.md), thống nhất v1.
2. Gán tên cho Thành viên 1–3 và xác nhận người tích hợp.
3. Làm các phần nền tảng theo interface có sẵn; mỗi người có thể dùng dữ liệu giả nhỏ để phát triển phần mình.
4. Ghép một pipeline nhỏ chạy xuyên suốt trước khi chạy grid chính. Sau đó mới mở rộng thực nghiệm.

## 2. Phân công đề xuất

| Vai trò | Tên | Phụ trách chính | Người kiểm tra |
|---|---|---|---|
| Thành viên 1 — dữ liệu và representation | Nguyễn Anh Quân | data.py, preprocessing.py, representation.py; EDA và baseline | Thành viên 2 |
| Thành viên 2 — reduction và thí nghiệm | Huỳnh Hoàng Anh | reduction.py, experiments.py, configs; nhánh chi2; tích hợp điều phối | Thành viên 3 |
| Thành viên 3 — classifier và đánh giá | Lương Hoàng Vĩnh Tiến | classifiers.py, pipelines.py, evaluation.py; nhánh SVD và biểu đồ so sánh | Thành viên 1 |

Thành viên 2 chịu trách nhiệm ghép runner, Thành viên 3 ghép các bước pipeline. Tích hợp là phần việc cụ thể, không để đến cuối mới tìm người làm.
Thành viên 1 quản lý thay đổi contracts.py; mọi thay đổi contract vẫn cần thống nhất với người dùng hàm đó.
File README/plan/docs do Thành viên 1 tổng hợp cập nhật từ đóng góp của cả nhóm.

## 3. Gói việc và sản phẩm bàn giao

### Thành viên 1

- [ ] Kiểm tra nguồn dataset, đọc file theo contract và ghi nguồn/ngày tải/hash.
- [ ] Xử lý dữ liệu lỗi, trùng lặp/xung đột nhãn; xuất audit.
- [ ] Tạo, lưu, nạp và kiểm tra split train/test cùng CV folds cố định.
- [ ] Triển khai preprocessing, CountVectorizer và TfidfTransformer chưa fit.
- [ ] Hoàn thành notebook 01 EDA; khi pipeline dùng chung sẵn sàng, hoàn thành notebook 02 baseline.
- [ ] Viết phần dataset, tiền xử lý, biểu diễn đặc trưng và baseline trong báo cáo.

Bàn giao: ba module có interface đúng; dataset audit và split dùng chung; notebook; hướng dẫn lấy dữ liệu; kết quả baseline xuất từ runner chung.
Kiểm tra bắt buộc: loại trùng đúng, nhãn đúng, split/fold không giao nhau, lưu/nạp khớp, từ chỉ có trong test không lọt vào vocabulary.

### Thành viên 2

- [ ] Triển khai reduction với ba chế độ, bao gồm SVD + normalize để Thành viên 3 sử dụng.
- [ ] Kiểm tra k hợp lệ; phối hợp runner ghi invalid đúng contract.
- [ ] Triển khai đọc/kiểm tra config, mở rộng grid, CV dùng folds chung và select_best.
- [ ] Triển khai lưu artifacts và tách phase cv/final; đối chiếu fingerprint khi nạp selection.
- [ ] Hoàn thành notebook 03 chi2; chạy grid thực nghiệm chính qua runner sau khi tích hợp đạt.
- [ ] Viết phần feature selection và quy trình thực nghiệm trong báo cáo.

Bàn giao: reduction.py, experiments.py, configs; CV results, selection và manifest; notebook chi2; một lệnh chạy chung cho cả nhóm.
Kiểm tra bắt buộc: không dùng test để chọn tham số, không tự cắt k, cùng fold cho mọi candidate, không ghi đè run, chọn lại từ CSV được.

### Thành viên 3

- [ ] Triển khai classifier factories và pipeline assembly đúng tên step.
- [ ] Từ chối tổ hợp SVD + MultinomialNB; kiểm tra builder trả đối tượng mới chưa fit.
- [ ] Triển khai metrics, final evaluation và timing protocol.
- [ ] Hoàn thành notebook 04 SVD với reducer dùng chung từ Thành viên 2.
- [ ] Hoàn thành notebook 05 phân tích: F1 CV theo k, chi phí toàn pipeline, confusion matrix test của cấu hình đã chọn.
- [ ] Viết phần feature extraction, đánh giá và tổng hợp bảng/hình cho báo cáo.

Bàn giao: ba module, notebook SVD/so sánh; metrics và timing đúng schema; hình có nhãn/đơn vị; không viết lại reducer riêng trong notebook.
Kiểm tra bắt buộc: confusion matrix [[TN,FP],[FN,TP]], f1 spam positive=1, timing không đếm hai lần, pipeline lưu/nạp dự đoán nhất quán nếu bật lưu model.

## 4. Phụ thuộc và thứ tự tích hợp

| Mốc | Cần có | Kết quả để đi tiếp |
|---|---|---|
| Contract v1 được thống nhất | Cả nhóm đọc docs và điền tên | Mỗi người biết interface và file phụ trách |
| Nền tảng có thể ghép | 1: data/preprocess/representation; 2: reduction; 3: classifier/pipeline/metrics | Pipeline nhỏ fit/predict được |
| Runner dùng chung | 2: CV/selection/artifacts; 3: final/timing; 1: split/folds | Một CV run nhỏ và một final run kiểm tra hoạt động |
| Chạy chính thức | Kiểm tra tích hợp đạt, config và split được cố định | CV results và test results tái lập được |
| Phân tích và báo cáo | Cả ba nhánh xuất cùng schema | Hình/bảng so sánh, giải thích đánh đổi và hạn chế |

Mỗi người có thể bắt đầu ngay phần mình; các kết quả nghiên cứu chỉ chạy sau khi runner chung đã được kiểm tra.
Final run kiểm tra ban đầu dùng dữ liệu giả hoặc holdout tạm từ training, không dùng test nghiên cứu để thử code.

## 5. Quy tắc phối hợp

- Một file có một người phụ trách chính. Người khác góp ý qua review, tránh sửa đồng thời cùng file.
- Mỗi gói việc dùng nhánh Git riêng; ghép thay đổi nhỏ có thể kiểm tra. Không commit dataset, môi trường ảo, model hoặc cache.
- Notebook gọi package dùng chung. Không tự đổi split, seed, preprocessing hoặc metric trong notebook riêng.
- Đổi chữ ký hàm/schema cần cập nhật docs, nơi gọi và thông báo hai thành viên còn lại trước khi ghép.
- Mọi người đọc paper liên quan phần mình và ghi vào references/literature_notes.md; không chỉ một người làm toàn bộ literature review.
- Mỗi người viết phần phương pháp/kết quả mình phụ trách. Cả nhóm cùng viết thảo luận, hạn chế, kết luận và chuẩn bị trả lời bảo vệ.
- Thí nghiệm bổ sung chỉ bắt đầu khi ba nhánh LinearSVC chạy và kết quả chính đã kiểm tra.

## 6. Tiêu chí hoàn thành một gói việc

- [ ] Đúng interface và schema v1; lỗi có thông báo đủ để tìm nguyên nhân.
- [ ] Có ví dụ chạy nhỏ và kiểm tra hành vi quan trọng trong tests/.
- [ ] Không rò rỉ dữ liệu hoặc thay đổi quy trình đánh giá chung.
- [ ] Không có đường dẫn tuyệt đối theo máy cá nhân trong code/config.
- [ ] Notebook chạy lại từ đầu, không phụ thuộc biến còn sót từ phiên trước.
- [ ] Người kiểm tra được phân công đã chạy lại và xác nhận đầu ra.
- [ ] Cập nhật tài liệu và đánh dấu gói việc hoàn thành.

Đến đây có thể giao việc cho các thành viên. Việc điền tên và xác nhận contract chung là bước bắt đầu; không cần đợi một người viết xong toàn bộ code mới chia.
