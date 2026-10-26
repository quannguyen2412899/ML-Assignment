# SMS Spam Classification — Feature Reduction Study

## 1. Project Overview

Dự án nghiên cứu bài toán **SMS Spam Classification** bằng các thuật toán Machine Learning truyền thống, tập trung vào việc đánh giá ảnh hưởng của các phương pháp xử lý và giảm số chiều đặc trưng văn bản (*Dimensionality Reduction*) đến hiệu quả phân loại.

Trong bài toán phân loại văn bản, các phương pháp biểu diễn như Bag-of-Words (BoW) và TF-IDF thường tạo ra không gian đặc trưng có số chiều lớn và tính thưa cao (*high-dimensional sparse data*).

Tuy nhiên, không phải tất cả đặc trưng đều cần thiết cho quá trình phân loại. Việc giảm chiều có thể giúp đơn giản hóa biểu diễn dữ liệu, nhưng đồng thời có nguy cơ làm mất thông tin hữu ích.

Dự án hướng đến việc **so sánh ba chiến lược xử lý đặc trưng**:

1. **No Dimensionality Reduction:** Sử dụng toàn bộ đặc trưng ban đầu.
2. **Feature Selection:** Lựa chọn một tập con các đặc trưng quan trọng.
3. **Feature Extraction:** Biến đổi dữ liệu sang một không gian đặc trưng mới có số chiều thấp hơn.

Thông qua các thí nghiệm, nhóm sẽ phân tích sự đánh đổi giữa chất lượng phân loại, số chiều đặc trưng và chi phí tính toán.

> **Project Status:** Planning / Proposal
>
> Các phương pháp và cấu hình dưới đây là kế hoạch triển khai dự kiến, chưa phải kết quả thực nghiệm cuối cùng.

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

**Dự kiến sử dụng:** [SMS Spam Collection — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

Bộ dữ liệu gồm 5.574 tin nhắn SMS tiếng Anh đã được gán nhãn:

| Label | Description |
|---|---|
| `ham` | Tin nhắn hợp lệ |
| `spam` | Tin nhắn rác |

### Planned Data Preparation

- Khảo sát dữ liệu và phân phối nhãn.
- Kiểm tra dữ liệu trùng lặp.
- Tiền xử lý văn bản (text cleaning, tokenization, normalization).
- Chia dữ liệu thành training và testing theo phương pháp stratified split.
- Xây dựng một quy trình preprocessing và đánh giá thống nhất cho các hướng thực nghiệm.

---

## 4. Proposed Methodology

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

**Planned Methods:**

- Feature Representation: TF-IDF.
- Primary Classifier: Linear Support Vector Machine (Linear SVM).
- Additional Classifiers: Multinomial Naive Bayes, RBF SVM.

**Mục đích:**

- Thiết lập baseline để so sánh với các phương pháp giảm chiều.
- Đánh giá hiệu quả của các classifier trên dữ liệu văn bản gốc.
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

**Planned Methods:**

- **Feature Selection:** Chi-squared (χ²), sử dụng `SelectKBest`.
- **Feature Representation:** TF-IDF trước khi lựa chọn đặc trưng bằng Chi-squared.
- **Primary Classifier:** Linear SVM.
- **Additional Classifiers:** Multinomial Naive Bayes, RBF SVM.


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

**Planned Methods:**

- **Feature Extraction:** Truncated Singular Value Decomposition (TruncatedSVD).
- **Feature Representation:** TF-IDF.
- **Normalization:** L2 Normalization sau SVD.
- **Primary Classifier:** Linear SVM.
- **Additional Classifier:** RBF SVM.

TruncatedSVD được sử dụng để tạo ra `k` thành phần mới từ ma trận đặc trưng ban đầu. Các thành phần này là tổ hợp tuyến tính của những đặc trưng gốc.

Đây là phương pháp **unsupervised feature extraction**, không sử dụng nhãn trong quá trình học phép biến đổi.

**Mục đích:**

- Đánh giá khả năng duy trì thông tin hữu ích sau khi nén đặc trưng.
- Khảo sát tác động của số thành phần được giữ lại.
- So sánh hiệu quả phân loại và chi phí tính toán với baseline và Feature Selection.

**Lưu ý:** TruncatedSVD có thể tạo ra đặc trưng mang giá trị âm, vì vậy Multinomial Naive Bayes không được sử dụng trực tiếp với đầu ra SVD trong kế hoạch hiện tại.

---

## 5. Experimental Design

### 5.1. Main Experiments

Trong giai đoạn thực nghiệm chính, nhóm dự kiến sử dụng **Linear SVM làm classifier cố định** để tập trung đánh giá tác động của phương pháp giảm chiều.

| Experiment | Feature Processing | Classifier |
|---|---|---|
| A1 | Original TF-IDF | Linear SVM |
| B1 | TF-IDF + Chi-squared Selection | Linear SVM |
| C1 | TF-IDF + TruncatedSVD + Normalization | Linear SVM |

Dự kiến khảo sát một số giá trị số chiều giữ lại:

`k = [50, 100, 200, 300]`

Các giá trị sẽ được điều chỉnh tùy theo kích thước đặc trưng thực tế và kết quả thử nghiệm ban đầu.

### 5.2. Additional Experiments

Các thí nghiệm bổ sung nhằm đánh giá ảnh hưởng của thuật toán phân loại.

| Feature Processing | Additional Classifier |
|---|---|
| Original TF-IDF | Multinomial NB, RBF SVM |
| TF-IDF + Chi-squared | Multinomial NB, RBF SVM |
| TF-IDF + TruncatedSVD | RBF SVM |

Phạm vi của các thí nghiệm bổ sung có thể được điều chỉnh theo tiến độ và kết quả của giai đoạn chính.

### 5.3. Evaluation Metrics

**Classification Performance:**

- Accuracy
- Precision (Spam)
- Recall (Spam)
- F1-score (Spam) — Primary Metric
- Confusion Matrix

**Computational Efficiency:**

- Training Time
- Inference Time
- Feature Transformation Time
- Total Pipeline Processing Time
- Memory Usage (nếu khả thi)

### 5.4. Evaluation Protocol

Dự kiến:

- Sử dụng stratified train/test split, ví dụ 80/20.
- Dùng stratified cross-validation trên training set để lựa chọn hyperparameter và số chiều phù hợp.
- Giữ nguyên test set để đánh giá cuối cùng.
- Fit các bước vectorization và dimensionality reduction chỉ bằng dữ liệu training tương ứng, nhằm tránh data leakage.
- Sử dụng cùng cách chia dữ liệu, metrics và điều kiện đánh giá để so sánh các nhánh.
- Đo lường chi phí toàn pipeline, không chỉ riêng thời gian huấn luyện classifier.

---

## 6. Expected Analysis

Sau khi thực hiện thí nghiệm, nhóm dự kiến tập trung phân tích:

**1. Classification Performance vs. Dimensionality**

Chất lượng phân loại thay đổi như thế nào khi giảm số chiều đặc trưng?

**2. Feature Selection vs. Feature Extraction**

Chi-squared và TruncatedSVD mang lại sự đánh đổi khác nhau như thế nào khi sử dụng cùng số chiều đầu ra và classifier?

Cần lưu ý rằng Chi-squared sử dụng nhãn trong quá trình chọn đặc trưng, trong khi TruncatedSVD không sử dụng nhãn.

**3. Computational Trade-offs**

Giảm chiều có thực sự giảm thời gian huấn luyện và suy luận khi xét toàn bộ chi phí xử lý dữ liệu không?

**4. Classifier Sensitivity**

Naive Bayes và SVM phản ứng như thế nào với các biểu diễn đặc trưng khác nhau?

Các phân tích sẽ dựa trên kết quả thực nghiệm, không giả định trước phương pháp nào tốt nhất.

---

## 7. Technology Stack (Tentative)

- **Language:** Python
- **Machine Learning:** Scikit-learn
- **Data Processing:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Development Environment:** Jupyter Notebook / Google Colab

---

## 8. Project Roadmap

- [ ] Khảo sát các nghiên cứu liên quan (Literature Review).
- [ ] Thu thập, phân tích và tiền xử lý dữ liệu.
- [ ] Xây dựng Branch A — Baseline.
- [ ] Xây dựng Branch B — Feature Selection.
- [ ] Xây dựng Branch C — Feature Extraction.
- [ ] Thực hiện thí nghiệm với các giá trị số chiều khác nhau.
- [ ] Triển khai các classifier bổ sung.
- [ ] Đánh giá và trực quan hóa kết quả.
- [ ] Phân tích, so sánh và rút ra kết luận.
- [ ] Hoàn thiện báo cáo và tài liệu dự án.

---

**Lưu ý:** README này mô tả kế hoạch nghiên cứu sơ bộ. Các cấu hình thí nghiệm, phương pháp luận và phạm vi dự án có thể được điều chỉnh trong quá trình thực hiện.

---

## 9. Codebase Design and Team Plan

Bộ khung hiện có giao diện hàm và tài liệu thiết kế; thuật toán ML chưa triển khai.

- [Thiết kế codebase](docs/design.md): phạm vi, luồng xử lý, module và cấu trúc thư mục.
- [Contract chung](docs/contracts.md): dữ liệu, giao diện hàm, cấu hình và kết quả.
- [Phân công nhóm 3 người](plan.md): gói việc, phụ thuộc, tiêu chí bàn giao; điền tên thành viên trước khi bắt đầu.
- [Cấu hình chính](configs/main.json): ba nhánh với LinearSVC.
- [Cấu hình mở rộng](configs/additional.json): NB/RBF SVM, mặc định tắt.

Năm module ML chính là data, preprocessing, representation, reduction, classifiers.
pipelines ghép các thành phần; experiments điều phối chạy; evaluation thống nhất đánh giá.
Đọc thiết kế và contract trước khi viết code. Notebook gọi lại package trong src/sms_spam.
