# Dữ liệu

Đặt file UCI SMS Spam Collection đã giải nén tại `raw/SMSSpamCollection`.
Giữ nguyên file gốc; không commit nội dung dataset. Dữ liệu chưa được tải trong bộ khung này.

`processed/main_v1/` sẽ chứa train.csv, test.csv và split.json do module data tạo.
Các nhánh dùng chung bộ chia và fold, không tự chia lại trong notebook.
Khi đổi dữ liệu hoặc chính sách chuẩn bị, dùng một thư mục processed mới.
Ghi nguồn, ngày tải và hash dữ liệu trong audit/manifest.

Nguồn dự kiến: [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
Chi tiết schema và loại trùng nằm trong [contracts](../docs/contracts.md).
