# SMS Spam Classification — Feature Reduction Study

## 1. Project Overview

Dự án nghiên cứu bài toán **SMS Spam Classification** bằng các thuật toán Machine Learning truyền thống, tập trung vào việc đánh giá ảnh hưởng của các phương pháp xử lý và giảm số chiều đặc trưng văn bản (*Dimensionality Reduction*) đến hiệu quả phân loại.

Trong bài toán phân loại văn bản, các phương pháp biểu diễn như Bag-of-Words (BoW) và TF-IDF thường tạo ra không gian đặc trưng có số chiều lớn và tính thưa cao (*high-dimensional sparse data*).

Tuy nhiên, không phải tất cả đặc trưng đều cần thiết cho quá trình phân loại. Việc giảm chiều có thể giúp đơn giản hóa biểu diễn dữ liệu, nhưng đồng thời có nguy cơ làm mất thông tin hữu ích.

Dự án hướng đến việc **so sánh ba chiến lược xử lý đặc trưng**:

1. **No Dimensionality Reduction:** Sử dụng toàn bộ đặc trưng ban đầu.
2. **Feature Selection:** Lựa chọn một tập con các đặc trưng quan trọng.
3. **Feature Extraction:** Biến đổi dữ liệu sang một không gian đặc trưng mới có số chiều thấp hơn.

Thông qua các thí nghiệm, nhóm đã phân tích sự đánh đổi giữa chất lượng phân loại, số chiều đặc trưng và chi phí tính toán.

> **Project Status:** Đã hoàn thành thực nghiệm chính (CV + test) cho ba nhánh với LinearSVC.
>
> Nhóm đã tổng hợp kết quả trong [năm notebook](notebooks/). Xem [hướng dẫn chạy lại](#10-cài-đặt-và-chạy-lại-thí-nghiệm) và [kết quả chính](#11-kết-quả-chính).

---

## 2. Research Objectives

### Main Objective

Đánh giá ảnh hưởng của các chiến lược giảm chiều đặc trưng đến hiệu quả của các mô hình Machine Learning trong bài toán phân loại tin nhắn SMS thành hai lớp **Spam** và **Ham**.

### Research Questions

- **RQ1:** Việc giảm số chiều đặc trưng ảnh hưởng như thế nào đến chất lượng phân loại so với sử dụng toàn bộ đặc trưng ban đầu?
- **RQ2:** Feature Selection và Feature Extraction khác nhau như thế nào về khả năng duy trì thông tin phục vụ phân loại?
- **RQ3:** Số chiều đặc trưng ảnh hưởng như thế nào đến thời gian huấn luyện, thời gian suy luận và chi phí tính toán?
- **RQ4 (optional):** Tác động của việc giảm chiều có phụ thuộc vào thuật toán phân loại được sử dụng hay không?

Dự án không giả định rằng giảm chiều luôn cải thiện hiệu năng. Kết quả nghiên cứu có thể chỉ ra những trường hợp giữ nguyên đặc trưng là lựa chọn tốt hơn.

---

## 3. Dataset

**Nguồn dữ liệu:** [SMS Spam Collection — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

Bộ dữ liệu gồm 5.574 tin nhắn SMS tiếng Anh đã được gán nhãn:

| Label | Description |
|---|---|
| `ham` | Tin nhắn hợp lệ |
| `spam` | Tin nhắn rác |

### Data Preparation

- Sau khi loại 415 bản ghi trùng, nhóm giữ lại 5.159 tin nhắn và chia phân tầng thành 4.127 tin train và 1.032 tin test.
- Cả ba nhánh cùng chuẩn hóa Unicode NFC, chuyển chữ thường, gom khoảng trắng và bỏ khoảng trắng ở hai đầu.
- `CountVectorizer` tách từ đơn và đếm số lần xuất hiện. `TfidfTransformer` chuyển ma trận đếm sang TF-IDF. Từ vựng học trên toàn bộ tập train gồm 7.658 từ.

---

## 4. Methodology

Dự án được chia thành ba nhánh thực nghiệm chính. Sơ đồ tổng quan dưới đây cho thấy
điểm chung của quy trình và sự khác nhau giữa ba chiến lược xử lý đặc trưng:

```mermaid
flowchart TD
    A[Raw Text] --> B[Preprocessing]
    B --> C{Feature Processing Strategy}
    C --> D["Branch A<br/>No Dimensionality Reduction"]
    C --> E["Branch B<br/>Feature Selection"]
    C --> F["Branch C<br/>Feature Extraction"]
    D --> G[Classifier]
    E --> G
    F --> G
    G --> H[Prediction]

```

### Branch A — No Dimensionality Reduction (Baseline)

**Ý tưởng:** Sử dụng toàn bộ không gian đặc trưng ban đầu để huấn luyện mô hình phân loại.

```mermaid
flowchart LR
    A[Raw Text] --> B[Preprocessing]
    B --> C[CountVectorizer]
    C --> D["TF-IDF<br/>Feature Representation"]
    D --> E["Classifier<br/>Primary: Linear SVM"]
    E --> F[Prediction]
```

**Methods:**

- Feature Representation: TF-IDF.
- Primary Classifier: Linear Support Vector Machine (Linear SVM).
- Additional Classifiers (optional): Multinomial Naive Bayes, RBF SVM.

**Mục đích:**

- Thiết lập baseline để so sánh với các phương pháp giảm chiều.
- Xác định chất lượng dự đoán và chi phí tính toán khi giữ toàn bộ đặc trưng.

### Branch B — Feature Selection
**Ý tưởng:** Lựa chọn một tập con các đặc trưng có mối liên hệ với nhãn phân loại, thay vì sử dụng toàn bộ từ vựng.

```mermaid
flowchart LR
    A[Raw Text] --> B[Preprocessing]
    B --> C[CountVectorizer]
    C --> D["TF-IDF<br/>Feature Representation"]
    D --> E["Chi-squared Selection<br/>χ² + SelectKBest<br/>Keep k best features"]
    E --> F["Classifier<br/>Primary: Linear SVM<br/>"]
    F --> G[Prediction]
```

Chi-squared được sử dụng để đánh giá mối liên hệ giữa từng đặc trưng và nhãn Spam/Ham, từ đó lựa chọn `k` đặc trưng có điểm cao nhất.

Đây là phương pháp **supervised feature selection** vì cần sử dụng nhãn của dữ liệu huấn luyện.

**Methods:**

- **Feature Selection:** Chi-squared (χ²), sử dụng `SelectKBest`.
- **Feature Representation:** TF-IDF trước khi lựa chọn đặc trưng bằng Chi-squared.
- **Primary Classifier:** Linear SVM.
- **Additional Classifiers (optional):** Multinomial Naive Bayes, RBF SVM.

**Mục đích:**

- Khảo sát ảnh hưởng của số lượng đặc trưng được giữ lại.
- Kiểm tra liệu có thể loại bỏ các đặc trưng ít hữu ích mà vẫn duy trì chất lượng phân loại.
- Đánh giá sự đánh đổi giữa số chiều, F1-score và chi phí tính toán.


### Branch C — Feature Extraction
**Ý tưởng:** Biến đổi không gian TF-IDF ban đầu thành một không gian đặc trưng mới có số chiều thấp hơn, thay vì lựa chọn trực tiếp các từ gốc.

```mermaid
flowchart LR
    A[Raw Text] --> B[Preprocessing]
    B --> C[CountVectorizer]
    C --> D["TF-IDF<br/>Feature Representation"]
    D --> E["TruncatedSVD<br/>Feature Extraction<br/>Keep k components"]
    E --> F["L2 Normalization"]
    F --> G["Classifier<br/>Primary: Linear SVM<br/>"]
    G --> H[Prediction]
```

**Methods:**

- **Feature Extraction:** Truncated Singular Value Decomposition (TruncatedSVD).
- **Feature Representation:** TF-IDF.
- **Normalization:** L2 Normalization sau SVD.
- **Primary Classifier:** Linear SVM.
- **Additional Classifier (optional):** RBF SVM.

TruncatedSVD được sử dụng để tạo ra `k` thành phần mới từ ma trận đặc trưng ban đầu. Các thành phần này là tổ hợp tuyến tính của những đặc trưng gốc.

Đây là phương pháp **unsupervised feature extraction**, không sử dụng nhãn trong quá trình học phép biến đổi.

**Mục đích:**

- Đánh giá khả năng duy trì thông tin hữu ích sau khi nén đặc trưng.
- Khảo sát tác động của số thành phần được giữ lại.
- So sánh hiệu quả phân loại và chi phí tính toán với baseline và Feature Selection.

**Lưu ý:** TruncatedSVD có thể tạo ra đặc trưng mang giá trị âm, vì vậy Multinomial Naive Bayes không được sử dụng trực tiếp với đầu ra SVD.

---

## 5. Experimental Design

### 5.1. Main Experiments

Trong giai đoạn thực nghiệm chính, nhóm đã sử dụng **Linear SVM làm classifier cố định** để tập trung đánh giá tác động của phương pháp giảm chiều.

| Experiment | Feature Processing | Classifier |
|---|---|---|
| A1 | Original TF-IDF | Linear SVM |
| B1 | TF-IDF + Chi-squared Selection | Linear SVM |
| C1 | TF-IDF + TruncatedSVD + Normalization | Linear SVM |

Nhóm đã đánh giá **45 cấu hình** bằng CV 5 fold. Mỗi nhánh thử `C = [0.1, 1, 10]`. Hai nhánh giảm chiều kết hợp từng giá trị `C` với `k = [50, 100, 200, 300, 500, 1000, 2000]`, tạo thành 3 cấu hình baseline, 21 cấu hình χ² và 21 cấu hình SVD.

Lưới ban đầu là `[50, 100, 200, 300]`; vì cả chi2 và SVD đều chọn giá trị biên `k = 300`, lưới được mở rộng tới 2000 (TruncatedSVD cần k nhỏ hơn số mẫu train mỗi fold, khoảng 3 300). Việc mở rộng chỉ dựa trên kết quả CV, không dựa trên test.

### 5.2. Additional Experiments

[Module phân loại](src/sms_spam/classifiers.py) đã hỗ trợ khởi tạo Multinomial NB và RBF SVM. Nhóm chưa chạy các thí nghiệm dưới đây. Các thí nghiệm này dành cho RQ4 (tùy chọn).

| Feature Processing | Additional Classifier |
|---|---|
| Original TF-IDF | Multinomial NB, RBF SVM |
| TF-IDF + Chi-squared | Multinomial NB, RBF SVM |
| TF-IDF + TruncatedSVD | RBF SVM |

### 5.3. Evaluation Metrics

**Classification Performance:**

- Accuracy
- Precision (Spam)
- Recall (Spam)
- F1-score (Spam) — Primary Metric
- Confusion Matrix

**Computational Efficiency:**

- Thời gian fit toàn pipeline trên tập train, tách riêng thời gian CV.
- Thời gian biến đổi đặc trưng, dự đoán của classifier và dự đoán toàn pipeline trên tập test. Mỗi phép đo lấy trung vị của 5 lần chạy sau một lần làm nóng.
- Tổng thời gian fit và dự đoán toàn pipeline. Hai phép đo riêng cho biến đổi đặc trưng và classifier không cộng thêm vào tổng.
- Memory Usage (nếu khả thi, chưa đo).

### 5.4. Evaluation Protocol

- Chia phân tầng train/test theo tỷ lệ 80/20 với `seed = 42`.
- Dùng chung 5 fold phân tầng trên tập train. Chọn cấu hình có F1 trung bình cao nhất cho lớp spam ở mỗi nhánh.
- Giữ nguyên test set để đánh giá cuối cùng.
- Fit các bước vectorization và dimensionality reduction chỉ bằng dữ liệu training tương ứng, nhằm tránh data leakage.
- Sử dụng cùng cách chia dữ liệu, metrics và điều kiện đánh giá để so sánh các nhánh.
- Đo lường chi phí toàn pipeline, không chỉ riêng thời gian huấn luyện classifier.

---

## 6. Analysis

[Notebook 05](notebooks/05_results_analysis.ipynb) tổng hợp ba nội dung phân tích sau.

**1. Classification Performance vs. Dimensionality**

Chất lượng phân loại thay đổi như thế nào khi giảm số chiều đặc trưng?

**2. Feature Selection vs. Feature Extraction**

Chi-squared và TruncatedSVD mang lại sự đánh đổi khác nhau như thế nào khi sử dụng cùng số chiều đầu ra và classifier?

Cần lưu ý rằng Chi-squared sử dụng nhãn trong quá trình chọn đặc trưng, trong khi TruncatedSVD không sử dụng nhãn.

**3. Computational Trade-offs**

Giảm chiều có thực sự giảm thời gian huấn luyện và suy luận khi xét toàn bộ chi phí xử lý dữ liệu không?

**4. Classifier Sensitivity (optional)**

Naive Bayes và SVM phản ứng như thế nào với các biểu diễn đặc trưng khác nhau?

---

## 7. Technology Stack

- **Language:** Python
- **Machine Learning:** Scikit-learn
- **Data Processing:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Development Environment:** Jupyter Notebook / Google Colab

---

## 8. Project Roadmap

- [x] Khảo sát các nghiên cứu liên quan (Literature Review).
- [x] Thu thập, phân tích và tiền xử lý dữ liệu.
- [x] Xây dựng Branch A — Baseline.
- [x] Xây dựng Branch B — Feature Selection.
- [x] Xây dựng Branch C — Feature Extraction.
- [x] Thực hiện thí nghiệm với các giá trị số chiều khác nhau.
- [x] Triển khai hàm khởi tạo LinearSVC, Multinomial NB và RBF SVM.
- [x] Đánh giá và trực quan hóa kết quả.
- [x] Phân tích, so sánh và rút ra kết luận.
- [ ] Tùy chọn — chạy thí nghiệm bổ sung ở mục 5.2.

---

## 9. Codebase Design and Team Plan

Các module trong `src/sms_spam` đã được triển khai và có test trong `tests/`.

- [Thiết kế codebase](docs/design.md): phạm vi, luồng xử lý, module và cấu trúc thư mục.
- [Contract chung](docs/contracts.md): dữ liệu, giao diện hàm, cấu hình và kết quả.
- [Tham số thực nghiệm](docs/parameters.md) mô tả các tham số cố định và cách chọn k và C bằng CV.
- [Kế hoạch phân công ban đầu](docs/plan.md) mô tả công việc của ba thành viên, các phần phụ thuộc và tiêu chí bàn giao.
- [Cấu hình chính](configs/main.json): ba nhánh với LinearSVC.
- [Cấu hình mở rộng](configs/additional.json): NB/RBF SVM, mặc định tắt.

Năm module ML chính là data, preprocessing, representation, reduction, classifiers.
pipelines ghép các thành phần; experiments điều phối chạy; evaluation thống nhất đánh giá.
Đọc thiết kế và contract trước khi viết code. Notebook gọi lại package trong src/sms_spam.

---

## 10. Cài đặt và chạy lại thí nghiệm

Yêu cầu Python 3.10+. Các kết quả trong mục 11 được tạo với scikit-learn 1.7.2, NumPy 2.3.5, SciPy 1.16.3, pandas 2.3.3 (phiên bản được ghi lại trong `manifest.json` của mỗi run).

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

Tải bộ dữ liệu UCI và đặt tệp `SMSSpamCollection` vào `data/raw/` (thư mục dữ liệu không được đưa lên git).

```bash
python -m pytest -q
```

```bash
python -m sms_spam.experiments --config configs/main.json --phase cv
```

```bash
python -m sms_spam.experiments --config configs/main.json --phase final --selection results/metrics/<cv_run_id>/selection.json
```

- Phase `cv` tạo (hoặc nạp) split chung trong `data/processed/main_v1/`, chạy CV 5 fold cho mọi cấu hình trên **tập train** và ghi `cv_results.csv`, `selection.json` vào `results/metrics/<run_id>/`. Tập test không được dùng.
- Phase `final` chỉ đánh giá các cấu hình trong `selection.json` trên tập test và ghi `test_results.csv`, `predictions.csv`. Không có tìm kiếm tham số ở bước này.
- Git không lưu `results/metrics/`. Các ID ở mục 11 dùng để đối chiếu với kết quả đã lưu trong notebook. Khi chạy lại, thay các ID trong notebook 02–05 bằng ID của lần chạy CV mới và lần chạy final tương ứng, rồi chọn Restart & Run All. Đặt `SAVE_FIGURES = True` để lưu hình vào `results/figures/`.

| Notebook | Nội dung |
|---|---|
| `01_data_exploration` | Khảo sát dữ liệu, trùng lặp, phân phối nhãn |
| `02_baseline` | Baseline TF-IDF + LinearSVC: chọn C, từ quan trọng, kết quả test |
| `03_feature_selection` | Nhánh chi2: F1 theo k và C, mức nén, từ được giữ, so với baseline |
| `04_feature_extraction` | Nhánh SVD: F1 theo k và C, phương sai giải thích, thành phần SVD |
| `05_results_analysis` | So sánh ba nhánh, chi phí, ma trận nhầm lẫn, phân tích lỗi |

---

## 11. Kết quả chính

Nguồn: CV run `20261116T072514Z-619d5804`, final run `20261116T072601Z-799c40d0`. Dữ liệu sau khi loại trùng: 5 159 tin (train 4 127, test 1 032 trong đó 128 spam); split 80/20 phân tầng, CV 5 fold, seed 42. Cấu hình của mỗi nhánh được chọn bằng F1 spam trung bình trên CV.

| Nhánh | k | C | F1 CV (mean ± std) | Precision test | Recall test | F1 test | Fit toàn pipeline |
|---|---|---|---|---|---|---|---|
| Baseline (7 658 từ) | – | 10 | 0.9349 ± 0.0173 | 0.9835 | 0.9297 | **0.9558** | ≈ 0.2 s |
| chi2 | 2000 | 1 | 0.9224 ± 0.0131 | **1.0000** | 0.8828 | 0.9378 | ≈ 0.2 s |
| TruncatedSVD + L2 | 2000 | 10 | **0.9426 ± 0.0088** | 0.9302 | **0.9375** | 0.9339 | ≈ 22 s |

- **RQ1:** SVD đạt F1 CV trung bình cao nhất (0.9426), tiếp theo là baseline (0.9349) và χ² (0.9224). Với k ≤ 300 cả hai nhánh giảm chiều đều thua baseline; từ k = 1000 đường cong F1 gần bão hòa. Trên test baseline cao nhất; thứ tự SVD/baseline đảo so với CV, phù hợp với việc test chỉ có 128 tin spam.
- **RQ2:** chi2 (có dùng nhãn) giữ precision (không chặn nhầm tin hợp lệ nào trên test) nhưng bỏ sót nhiều spam; SVD (không dùng nhãn) giữ recall nhưng chặn nhầm nhiều tin hợp lệ hơn.
- **RQ3:** trên tập dữ liệu nhỏ này, giảm chiều không làm pipeline nhanh hơn đáng kể; SVD còn làm thời gian fit tăng khoảng 100 lần.

Chi tiết và hạn chế: xem phần nhận xét cuối các notebook 02–05.
