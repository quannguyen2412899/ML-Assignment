# Kiểm tra cần bổ sung khi triển khai

Hiện chỉ có khung hàm; chưa có kiểm tra thuật toán chạy đạt.
Mỗi thành viên bổ sung kiểm tra cho phần phụ trách, ưu tiên các hành vi sau:

| Phần | Trường hợp cần kiểm tra | Phụ trách |
|---|---|---|
| Dữ liệu | Nhãn lạ, text rỗng, trùng cùng nhãn, trùng khác nhãn; split/fold không giao nhau; save/load fingerprint khớp | 1 |
| Preprocess/representation | Giữ số dòng/thứ tự; từ riêng của test không vào vocabulary; TF-IDF sparse và không âm | 1 |
| Reduction/runner | Baseline passthrough, chi2/SVD đúng k, normalize sau SVD, k invalid, CV không nhận test | 2 |
| Pipeline/metrics | Từ chối SVD+NB; mỗi builder trả instance mới; confusion matrix đúng thứ tự; zero_division | 3 |
| Artifacts | Round-trip CSV/JSON, chọn lại được cấu hình, không ghi đè run, final từ chối sai hash | 2 |
| Tích hợp | Dataset giả nhỏ → CV → selection → final → bảng kết quả; một người khác chạy lại | Cả nhóm |

Với dữ liệu giả ít mẫu, dùng config riêng có cv_folds/k phù hợp; không đổi ngầm config nghiên cứu.
