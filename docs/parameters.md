# Tham số tường minh cho thực nghiệm chính

Phạm vi: ba nhánh baseline, chi2, svd với LinearSVC trong [main.json](../configs/main.json).
Không thay đổi additional.json trong lần cập nhật này.

## 1. Cách đọc cấu hình

- Input là dữ liệu truyền vào fit/transform/predict. Tham số dưới đây là lựa chọn đặt khi tạo thành phần, không phải dữ liệu đã học.
- Output ma trận là kết quả transform/fit_transform; fit trả về đối tượng đã học. Classifier dùng predict để trả nhãn.
- Tham số có mặt trong JSON không đồng nghĩa đó là tham số khảo sát. Chỉ k và C nằm trong grid của thực nghiệm chính; các lựa chọn còn lại giữ cố định.
- Giá trị cấu hình nằm trong main.json. Tài liệu này giải thích cách dùng; không được tự sửa giá trị riêng trong code.

| Thành phần | Input lúc học | Output khi sử dụng | Trạng thái học được |
|---|---|---|---|
| CountVectorizer | List văn bản train sau preprocess; không cần y | Ma trận đếm sparse (n,V) | Từ vựng và thứ tự cột |
| TfidfTransformer | Ma trận đếm train; không cần y | TF-IDF sparse (n,V), không âm | IDF theo V cột |
| SelectKBest(chi2) | TF-IDF train và y_train | Các cột được chọn, sparse (n,k) | Điểm đặc trưng và các cột được giữ |
| TruncatedSVD | TF-IDF train; không cần y | Dense (n,k), có thể âm | Phép chiếu components_ |
| Normalizer | Ma trận sau SVD; không cần học thống kê | Dense (n,k), chuẩn hóa theo hàng | Không có trạng thái thống kê học từ train |
| LinearSVC | Đặc trưng train và y_train | Nhãn (n,), 0=ham, 1=spam | coef_, intercept_ |

V là số feature học từ training fold; n là số mẫu đang transform; k là số chiều giữ lại.
Transform/predict không cần nhãn và không học lại. Với Count/TF-IDF/chi2/SVD, luôn dùng trạng thái từ train tương ứng.

## 2. Preprocessing — config.preprocessing

| Key | Giá trị chốt | Khi áp dụng | Ý nghĩa |
|---|---|---|---|
| unicode_normalization | "NFC" | Biến đổi văn bản train/validation/test | Chuẩn hóa biểu diễn Unicode |
| lowercase | true | Biến đổi văn bản | Chuyển chữ thường |
| collapse_whitespace | true | Biến đổi văn bản | Gom các whitespace liên tiếp thành một dấu cách |
| strip | true | Biến đổi văn bản | Bỏ whitespace đầu/cuối |

Thứ tự: Unicode → lowercase → collapse whitespace → strip.
Các quyết định cố định trong contract, chưa cung cấp tùy chọn: không stemming/lemmatization, không thay URL/số bằng token đặc biệt, không xóa stop words tại preprocessing.
Giữ text gốc trong dataset; pipeline xử lý bản văn bản đầu vào. Làm sạch để nhận diện duplicate vẫn theo quy tắc riêng trong design.md, không lấy config này để đổi khóa trùng.

## 3. CountVectorizer — config.representation.count

| Key | Giá trị chốt | Fit hay transform? | Ý nghĩa |
|---|---|---|---|
| analyzer | "word" | Cả hai | Tạo đặc trưng theo từ |
| ngram_range | [1,1] | Cả hai | Chỉ unigram; builder đổi list thành tuple |
| lowercase | false | Cả hai | Lowercase đã do preprocessing thực hiện |
| strip_accents | null | Cả hai | Không loại dấu |
| stop_words | null | Cả hai | Không loại stop words |
| token_pattern | `(?u)\b\w\w+\b` | Cả hai | Token từ hai ký tự chữ/số/underscore; dấu câu ngăn cách |
| min_df | 1 | Fit | Giữ token xuất hiện trong ít nhất một văn bản train |
| max_df | 1.0 | Fit | Không loại token do document frequency quá cao |
| max_features | null | Fit | Không giới hạn số feature trước bước reduction |
| binary | false | Transform/fit_transform | Trả số đếm, không chỉ đánh dấu có/không |

Builder không truyền vocabulary, tokenizer hay preprocessor riêng: dùng text đầu ra của preprocessing và học vocabulary từ train.
[API CountVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html).

## 4. TF-IDF — config.representation.tfidf

| Key | Giá trị chốt | Fit hay transform? | Ý nghĩa |
|---|---|---|---|
| use_idf | true | Fit và transform | Học và áp dụng IDF |
| smooth_idf | true | Fit | Làm trơn cách tính IDF |
| sublinear_tf | false | Transform | Không đổi tf thành 1+log(tf) |
| norm | "l2" | Transform | Chuẩn hóa vector TF-IDF theo hàng |

TfidfTransformer nhận ma trận đếm, không nhận text trực tiếp; số cột không đổi.
[API TfidfTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfTransformer.html).

## 5. Reduction — config.reduction

| Thành phần / key | Giá trị chốt / nguồn | Fit hay transform? | Ý nghĩa |
|---|---|---|---|
| chi2.score_func | "chi2" | Fit với X,y | Builder ánh xạ chuỗi thành hàm sklearn chi2 |
| SelectKBest.k | ExperimentSpec.k từ experiments.k_values | Fit chọn điểm; transform giữ cột | Không đặt k lần nữa trong reduction |
| svd.algorithm | "randomized" | Fit | Thuật toán học phép chiếu |
| svd.n_iter | 5 | Fit | Số vòng lặp của randomized SVD |
| TruncatedSVD.n_components | ExperimentSpec.k | Fit; quyết định chiều transform | Số thành phần đầu ra |
| TruncatedSVD.random_state | protocol.seed=42 | Fit | Cố định ngẫu nhiên |
| normalizer.norm | "l2" | Transform | Chuẩn hóa từng vector sau SVD |
| normalizer.copy | true | Transform | Không sửa trực tiếp ma trận đầu vào |

| Nhánh | Step reduce | Step normalize |
|---|---|---|
| baseline | passthrough | passthrough |
| chi2 | SelectKBest(chi2, k) | passthrough |
| svd | TruncatedSVD(n_components=k, ...) | Normalizer từ config |

Normalizer không dùng seed hay y, không giảm chiều; vector zero giữ zero. Không thêm normalize sau chi2 trong thiết kế hiện tại.
Các tùy chọn kỹ thuật còn lại của SVD không ghi trong JSON dùng mặc định thư viện theo mục 8; không tự đổi trong code.
[SelectKBest](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectKBest.html), [TruncatedSVD](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html), [Normalizer](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.Normalizer.html).

## 6. LinearSVC — experiments.classifiers[].fixed_params và grid

| Key | Giá trị chốt / nguồn | Khi sử dụng | Ý nghĩa |
|---|---|---|---|
| C | grid: [0.1,1.0,10.0] | Fit | Mức regularization cần chọn bằng CV |
| penalty | "l2" | Fit | Dạng regularization |
| loss | "squared_hinge" | Fit | Hàm mất mát |
| dual | "auto" | Fit | Thư viện chọn cách giải theo dữ liệu và tổ hợp tham số |
| tol | 0.0001 | Fit | Ngưỡng dừng tối ưu |
| max_iter | 10000 | Fit | Giới hạn số vòng lặp; phải kiểm tra convergence warning |
| class_weight | null | Fit | Không thêm trọng số lớp |
| fit_intercept | true | Fit | Học hệ số chặn |
| intercept_scaling | 1.0 | Fit | Scaling cho đặc trưng hằng khi học hệ số chặn |
| random_state | protocol.seed=42 | Fit nếu solver dùng ngẫu nhiên | Không ghi lại seed trong fixed_params |

Predict không nhận lại C/max_iter: dùng trọng số đã học. decision_function trả điểm quyết định, không phải xác suất.
Dual="auto" có thể chọn solver khác giữa các kích thước đặc trưng; ghi lựa chọn này khi diễn giải thời gian.
[API LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html).

## 7. Quy trình và phép đo

Các lựa chọn này đã có trong main.json/contract, tiếp tục giữ nguyên:

- protocol.seed=42: nguồn seed chung; holdout 80/20 và CV 5 fold đều stratified, shuffle, dùng split/folds đã lưu theo contract.
- protocol.selection_metric="f1_spam", n_jobs=1; khi bằng điểm dùng quy tắc select_best trong contract.
- experiments.k_values=[50,100,200,300,500,1000,2000]; baseline không có k. Không thêm các tham số cố định vào grid. k lớn nhất phải nhỏ hơn số mẫu train của mỗi fold để TruncatedSVD hợp lệ.
- output.prediction_repeats=5; warm-up một lần và lấy median theo contract. Không huấn luyện lại trong các lượt predict.

## 8. Giới hạn cấu hình và trách nhiệm triển khai

- Những key tường minh của main.json phải được đọc và chuyển tiếp; thiếu key bắt buộc là lỗi, không tự lấp bằng mặc định.
- Không cần sao chép mọi tham số API vào JSON. Những tham số kỹ thuật không được nêu ở đây dùng mặc định của cùng phiên bản thư viện đã thống nhất.
- Trước khi chạy thí nghiệm chính, nhóm khóa phiên bản thư viện trong môi trường đã kiểm tra. requirements.txt chỉ nêu phụ thuộc; chưa thay thế file khóa phiên bản.
- Manifest lưu cả config snapshot và resolved_parameters từ từng step để biết đầy đủ các mặc định thực tế; cách serialize nằm trong contracts.md.
- Giá trị đã học như vocabulary_/idf_/components_/coef_ thuộc fitted model, không đặt trong main.json.
- Đây là thiết kế và giao diện để triển khai; các hàm vẫn NotImplementedError. Chưa huấn luyện mô hình hoặc đo kết quả.
