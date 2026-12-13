# Thiết kế codebase — SMS Spam Classification

Trạng thái: thiết kế v1 và khung giao diện; thuật toán chưa được triển khai.
Tài liệu này chốt bước 1–4. Phân công và tiêu chí bàn giao nằm trong [plan.md](plan.md).
Chi tiết đầu vào, đầu ra nằm trong [contracts.md](contracts.md).
Các tham số tường minh của thực nghiệm chính và giai đoạn sử dụng nằm trong [parameters.md](parameters.md).

## 1. Phạm vi đã chốt

Mục tiêu là so sánh chất lượng phân loại và chi phí xử lý của ba cách biểu diễn đầu vào classifier.

| Nhánh | Luồng đặc trưng | Classifier chính |
|---|---|---|
| `baseline` | CountVectorizer → TF-IDF → giữ nguyên | LinearSVC |
| `chi2` | CountVectorizer → TF-IDF → SelectKBest(chi2) | LinearSVC |
| `svd` | CountVectorizer → TF-IDF → TruncatedSVD → L2 Normalizer | LinearSVC |

- Linear SVM được triển khai bằng `LinearSVC`, không thay bằng `SVC(kernel="linear")` giữa các nhánh.
- Khảo sát `k = [50, 100, 200, 300, 500, 1000, 2000]`; thử `C = [0.1, 1.0, 10.0]` cho cả ba nhánh. Lưới ban đầu dừng ở 300 và cả chi2 lẫn SVD đều chọn đúng giá trị biên, nên lưới được mở rộng (SVD cần k < số mẫu train mỗi fold, khoảng 3300).
- Metric chọn cấu hình: F1 của spam. Báo cáo thêm precision/recall spam, accuracy, confusion matrix và thời gian.
- Hoàn thành thực nghiệm chính trước. MultinomialNB cho baseline/chi2 và SVC(kernel="rbf") cho cả ba nhánh là phần bổ sung, mặc định tắt.
- Không dùng MultinomialNB sau SVD. Không mở rộng sang deep learning, web demo hoặc triển khai dịch vụ trong phạm vi hiện tại.
- Không giả định giảm chiều sẽ tốt hơn. Memory usage là phần tùy chọn, không phải điều kiện bàn giao bản đầu.

## 2. Luồng thực thi chung

```mermaid
flowchart TD
    A[File SMS gốc] --> B[Đọc và kiểm tra schema, nhãn]
    B --> C[Kiểm tra dữ liệu thiếu, trùng và xung đột nhãn]
    C --> D[Chia stratified train/test cố định và lưu split]
    D --> E[Chỉ dùng train: tạo các fold CV dùng chung]
    E --> F[Pipeline mới cho mỗi cấu hình và mỗi fold]
    F --> G[Preprocess văn bản]
    G --> H[CountVectorizer rồi TF-IDF]
    H --> I{Nhánh}
    I --> J[Giữ nguyên]
    I --> K[Chi-squared]
    I --> L[SVD rồi L2 Normalize]
    J --> M[Classifier]
    K --> M
    L --> M
    M --> N[Đánh giá validation trong CV]
    N --> O[Chọn tham số theo F1 spam trung bình CV]
    O --> P[Fit pipeline mới trên toàn bộ train]
    D --> Q[Test được giữ lại]
    P --> R[Đánh giá cuối và đo thời gian]
    Q --> R
    R --> S[Lưu kết quả, cấu hình, dự đoán và biểu đồ]
```

Đọc dữ liệu và loại trùng là bước chuẩn bị dataset. Preprocessing trong pipeline là biến đổi văn bản theo từng tin nhắn.
Mọi bước học từ tập dữ liệu, gồm từ vựng, IDF, chi2 và SVD, chỉ fit trên phần train tương ứng.
Không tạo một ma trận TF-IDF toàn bộ dữ liệu rồi mới chia tập hoặc chạy CV.

## 3. Các module và hướng phụ thuộc

| Module | Trách nhiệm | Không phụ trách |
|---|---|---|
| `data.py` | Đọc, kiểm tra, loại trùng, chia và lưu train/test cùng CV folds | Vector hóa, chọn mô hình |
| `preprocessing.py` | Chuẩn hóa từng văn bản và tạo transformer | Học từ vựng, lọc từ theo thống kê toàn tập |
| `representation.py` | Tạo CountVectorizer và TfidfTransformer chưa fit | Đọc file, tự fit dữ liệu |
| `reduction.py` | Tạo giữ nguyên/chi2/SVD và bước normalize tương ứng | Chọn k bằng test, tự huấn luyện classifier |
| `classifiers.py` | Tạo classifier chưa fit từ tên và tham số | Chia tập, đánh giá |
| `pipelines.py` | Ghép năm bước ML theo cấu hình và kiểm tra tổ hợp hợp lệ | Điều phối vòng lặp thí nghiệm |
| `evaluation.py` | Tính metrics và đánh giá cuối có đo thời gian | Chọn cấu hình bằng test |
| `experiments.py` | Đọc cấu hình, mở rộng grid, CV, chọn cấu hình, lưu kết quả, CLI | Viết lại các bước ML |
| `contracts.py` | Các kiểu dữ liệu trao đổi giữa module | Thuật toán và đọc/ghi file |

Hướng phụ thuộc: `experiments → data / pipelines / evaluation`; `pipelines → preprocessing / representation / reduction / classifiers`.
Các module dùng `contracts`; không import ngược từ module ML vào `experiments`.

Tên step cố định trong sklearn Pipeline:

```text
preprocess → counts → tfidf → reduce → normalize → classifier
```

`reduce` và `normalize` dùng `"passthrough"` nếu nhánh không cần. Mỗi builder trả về đối tượng mới, chưa fit.
Ví dụ tên tham số: `classifier__C`, `reduce__k`, `reduce__n_components`.
`reduction.py` chứa cả normalize sau SVD vì đây là phần riêng của nhánh extraction.
Builder nhận `config["reduction"]` qua keyword bắt buộc `config`; pipeline chuyển tiếp nguyên section.
Các builder còn lại nhận section tương ứng; không tự đặt giá trị khác với main.json.

## 4. Quyết định dữ liệu và thực nghiệm

### Chuẩn bị dữ liệu

- Đầu vào bản đầu: file UCI `SMSSpamCollection`, không có header, mỗi dòng `label<TAB>text`. Tách ở tab đầu tiên.
- `ham=0`, `spam=1`. Nhãn ngoài hai giá trị, text thiếu/rỗng hoặc dòng lỗi phải báo lỗi kèm vị trí; không bỏ âm thầm.
- Khóa trùng: Unicode NFC → casefold → thu gọn whitespace → strip. Giữ text gốc trong cột `text`.
- Cùng khóa và cùng nhãn: giữ dòng xuất hiện đầu tiên; ghi số dòng loại. Cùng khóa nhưng khác nhãn: dừng để nhóm kiểm tra.
- `sample_id` là SHA-256 hex của khóa trùng. Dùng để đối chiếu split, không đưa vào đặc trưng.
- Ghi số lượng thực đọc và sau làm sạch; không hardcode số mẫu từ README.

### Chia tập và chọn cấu hình

- Sau loại trùng: stratified train/test 80/20, seed 42. Lưu thứ tự sample_id và các fold để cả nhóm tái sử dụng.
- CV: 5-fold stratified, shuffle, seed 42, chỉ trên train. Không tạo fold riêng cho từng nhánh.
- CV từng candidate dùng cùng fold và pipeline mới; lưu kết quả từng fold rồi mean/std (population, ddof=0).
- Chọn riêng một cấu hình tốt nhất cho mỗi cặp nhánh/classifier bằng mean F1 spam.
- Nếu bằng điểm: chọn std F1 thấp hơn; nếu còn bằng thì chọn candidate_id nhỏ hơn theo thứ tự từ điển. Không dùng test để phá hòa.
- `k` phải hợp lệ trên mọi training fold: với chi2, `1 <= k <= số feature`; với SVD randomized, dùng giới hạn bảo thủ `1 <= k < min(số mẫu train fold, số feature)`.
- Không tự cắt k. Candidate không hợp lệ phải ghi `status=invalid` và lý do; chỉ chọn candidate có đầy đủ 5 fold thành công. Nếu không còn candidate hợp lệ thì dừng nhánh.
- Lỗi chương trình ngoài trường hợp k không hợp lệ phải làm lần chạy thất bại, không được chuyển thành điểm 0.
- Test chỉ đánh giá cấu hình đã chọn. Biểu đồ theo k dùng CV; không điều chỉnh k hoặc C dựa trên test.

### Preprocessing và representation bản đầu

- Chuẩn hóa Unicode NFC, lowercase và thu gọn whitespace; giữ số, URL và nội dung còn lại trước vectorizer.
- Chưa dùng stemming, lemmatization hoặc stop-word removal trong bản đầu để giữ phạm vi gọn.
- CountVectorizer: word unigram, `lowercase=False` vì preprocessing đã xử lý, `min_df=1`, không giới hạn max_features.
- Token pattern được ghi rõ trong config: token gồm ít nhất 2 ký tự chữ/số/underscore; dấu câu được vectorizer xử lý theo quy tắc này.
- TfidfTransformer: `norm="l2"`, `use_idf=True`, `smooth_idf=True`, `sublinear_tf=False`.
- Nhánh chi2 nhận TF-IDF không âm. Nhánh SVD nhận TF-IDF thưa và cho đầu ra dense; không ép toàn bộ TF-IDF thành dense.

## 5. Cấu trúc thư mục

```text
workspace/
├── README.md                    # Tổng quan đề tài và điểm bắt đầu
├── pyproject.toml               # Cài package src/sms_spam
├── requirements.txt             # Thư viện cần có, chưa khóa phiên bản
├── configs/
│   ├── main.json                # Thực nghiệm chính
│   └── additional.json          # Phần mở rộng, mặc định tắt
├── docs/
│   ├── design.md                # Phạm vi, luồng và thiết kế
│   ├── contracts.md             # Chữ ký hàm và schema
│   ├── parameters.md            # Tham số và protocol thực nghiệm
│   └── plan.md                  # Phân công, phụ thuộc, bàn giao
├── src/sms_spam/
│   ├── __init__.py
│   ├── contracts.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── representation.py
│   ├── reduction.py
│   ├── classifiers.py
│   ├── pipelines.py
│   ├── evaluation.py
│   └── experiments.py
├── notebooks/                   # 01 EDA, 02 baseline, 03 chi2, 04 SVD, 05 so sánh
├── data/
│   ├── README.md
│   ├── raw/                     # Dữ liệu gốc, không commit
│   └── processed/               # Dataset, split/folds đã lưu, không commit
├── results/
│   ├── README.md
│   ├── metrics/                 # Mỗi lần chạy một thư mục riêng
│   └── figures/                 # Hình xuất để viết báo cáo
├── models/                      # Pipeline đã fit, không commit
├── references/literature_notes.md
├── reports/
│   ├── proposal/
│   ├── final/
│   └── slides/
└── tests/README.md              # Danh sách kiểm tra cần triển khai sau
```

Notebook dùng lại package `sms_spam`; không chứa một bản thuật toán độc lập. Không chia code theo tên thành viên.
Các file `.gitkeep` chỉ giữ thư mục trống trong Git. `data/raw`, `data/processed` và `models` chỉ theo dõi `.gitkeep`.

## 6. Cách bắt đầu triển khai

Đọc `docs/contracts.md`, sau đó điền người phụ trách trong `docs/plan.md`. Cài môi trường Python 3.10+ riêng cho dự án:

```text
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m sms_spam.experiments --help
```

Sau khi nhóm hoàn thành thuật toán, lệnh mục tiêu là:

```text
python -m sms_spam.experiments --config configs/main.json --phase cv
python -m sms_spam.experiments --config configs/main.json --phase final --selection results/metrics/<run_id>/selection.json
```

Các lệnh trên chạy từ thư mục gốc. Hiện tại chỉ `--help` hoạt động; các hàm nghiệp vụ chủ động báo `NotImplementedError`.
Bản làm rõ tham số chỉ sửa thiết kế, cấu hình main.json và chữ ký/docstring; các hàm nghiệp vụ vẫn chưa triển khai.
Không có kết quả mô hình trong bộ khung này. `requirements.txt` là danh sách phụ thuộc dự kiến; nhóm khóa phiên bản môi trường sau lần tích hợp đầu và lưu phiên bản thực tế trong mỗi run.

## 7. Tài liệu API tham chiếu

- Pipeline hỗ trợ ghép các bước biến đổi và estimator cuối: [sklearn Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html).
- Có thể dùng GridSearchCV cho vòng tìm kiếm; nếu dùng, giữ toàn bộ pipeline bên trong và quy ước lựa chọn ở trên: [GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html).
- TruncatedSVD hỗ trợ đầu vào sparse: [TruncatedSVD](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html).
