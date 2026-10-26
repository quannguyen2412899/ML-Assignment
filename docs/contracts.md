# Contract chung — phiên bản 1

Đọc cùng [design.md](design.md). Chữ ký trong `src/sms_spam` là giao diện cần triển khai.
Đổi chữ ký, schema hoặc tên Pipeline step phải thống nhất với người đang dùng module trước khi sửa; cập nhật tài liệu và nơi gọi trong cùng thay đổi.

## 1. Quy ước chung

- Python 3.10+, UTF-8. Tên code và cột dữ liệu dùng tiếng Anh; ghi chú và báo cáo có thể dùng tiếng Việt.
- Không có tác dụng phụ khi import. Builder không đọc file, không fit và không ghi kết quả.
- Lỗi file: `FileNotFoundError`; lỗi dữ liệu/cấu hình/tổ hợp: `ValueError`; lỗi chưa triển khai: `NotImplementedError`.
- Không bắt mọi exception rồi tiếp tục. Chỉ trường hợp k không hợp lệ được ghi invalid theo design.
- Đường dẫn tương đối trong config được tính từ thư mục gốc chứa `pyproject.toml`, kể cả khi đọc từ notebook.
- JSON chỉ chứa kiểu JSON chuẩn, dùng `null` cho giá trị không có; không ghi NaN/Infinity, không serialize trực tiếp NumPy scalar.
- Không đưa dữ liệu test vào API chọn cấu hình `cross_validate`.

## 2. Dữ liệu trao đổi

### Dataset chuẩn

`pandas.DataFrame`, đúng ba cột theo thứ tự `sample_id`, `text`, `label`:

| Cột | Kiểu | Điều kiện |
|---|---|---|
| sample_id | str | SHA-256 hex, duy nhất sau chuẩn bị |
| text | str | Nội dung gốc hợp lệ, không rỗng; chưa vector hóa |
| label | int | 0=ham, 1=spam |

`load_data` đọc và kiểm tra nhãn/text, tạo sample_id; có thể còn sample_id trùng.
`prepare_data` phát hiện xung đột, loại trùng và trả `PreparedData(frame, audit)`; không đổi text gốc.
`audit`: `raw_rows`, `duplicate_rows_removed`, `prepared_rows`, `ham_rows`, `spam_rows`, `dedup_policy`.

`DatasetSplit(train, test, cv_folds, manifest)`:

- `train` và `test`: DataFrame chuẩn, đã reset index 0..n-1, giữ thứ tự đã lưu.
- `cv_folds`: list các cặp `(train_positions, validation_positions)`; mỗi phần tử là list int vị trí tương đối trong **train**, dùng `.iloc`.
- `manifest`: schema_version, seed, test_size, cv_folds_count, raw_file_sha256, prepared_data_sha256, dedup_policy, train_ids, test_ids, cv_folds.
- `prepared_data_sha256`: hash UTF-8 của JSON records `[[sample_id,text,label],...]` sắp theo sample_id, `ensure_ascii=False`, `separators=(",", ":")`. Đây là quy ước fingerprint cố định.
- Fold trong manifest được lưu dưới dạng `{"train_positions": [...], "validation_positions": [...]}`.
- Kiểm tra hai lớp tồn tại trong từng phần cần đánh giá; không giao sample_id giữa train/test hoặc train/validation; validation folds phủ train đúng một lần.
- Không tái tạo split âm thầm nếu fingerprint khác. Tạo dataset/split mới có đường dẫn mới rồi chạy lại toàn bộ nhánh.
- `save_split`: lưu `train.csv`, `test.csv`, `split.json` vào processed_dir, không ghi đè nếu đã tồn tại. `load_split` kiểm tra fingerprint/schema/phân vùng trước khi trả về.

### ExperimentSpec

Đối tượng dataclass gồm `candidate_id`, `branch`, `classifier`, `k`, `classifier_params`.

- branch: `baseline | chi2 | svd`.
- classifier: `linear_svm | multinomial_nb | rbf_svm`.
- baseline có k=None; chi2/svd có k là số nguyên dương.
- candidate_id xác định duy nhất trong một run, sinh ổn định từ branch/classifier/k/params JSON chuẩn; cùng đầu vào phải cho cùng id.
- Classifier params là tên tham số sklearn không có tiền tố, ví dụ `{"C": 1.0}`. Cấu hình fixed và grid không được dùng cùng key.
- Không thay đổi spec hoặc config sau khi đưa vào vòng CV.

### ClassificationMetrics và FinalEvaluation

`ClassificationMetrics`: accuracy, precision_spam, recall_spam, f1_spam, confusion_matrix.
Tất cả metric trong [0,1], dùng positive label 1, `zero_division=0` và confusion matrix `labels=[0,1]`:

```text
[[TN, FP],
 [FN, TP]]
```

`FinalEvaluation`: fitted_pipeline, predictions (list int theo thứ tự test), metrics, timings, n_features_before, n_features_after.
Feature count trước/sau reduction được đọc từ các bước đã fit; không fit lại và không tính normalize như một lần giảm chiều nữa.

## 3. Giao diện các module

| Hàm | Đầu vào | Đầu ra và trách nhiệm |
|---|---|---|
| data.load_data(path) | Path file gốc | DataFrame chuẩn, kiểm tra từng dòng |
| data.prepare_data(frame) | Dataset chưa loại trùng | PreparedData và audit |
| data.make_split(prepared, config) | PreparedData, toàn bộ config | DatasetSplit; seed/test/CV từ config |
| data.save_split(split, directory) | DatasetSplit | Ghi CSV + split.json; không trả dữ liệu |
| data.load_split(directory) | Thư mục đã lưu | DatasetSplit đã kiểm tra |
| preprocessing.clean_text(text, config=...) | Một str, config["preprocessing"] bắt buộc | str; thuần, không học thống kê |
| preprocessing.clean_texts(texts, config=...) | Sequence[str], config["preprocessing"] bắt buộc | list[str], giữ nguyên số lượng/thứ tự |
| preprocessing.build_preprocessor(config) | config["preprocessing"] | Transformer sklearn chưa fit; có thể dùng FunctionTransformer với hàm top-level để lưu model được |
| representation.build_representation(config) | config["representation"] | list step `counts`, `tfidf`, chưa fit |
| reduction.build_reduction(branch, k, seed, config=...) | Tên nhánh, k, seed và config["reduction"] bắt buộc | list step `reduce`, `normalize`; đọc tham số cố định từ config, kiểm tra k theo ma trận lúc fit |
| classifiers.build_classifier(name, params, seed) | Tên, dict tham số, seed | Estimator chưa fit; seed chỉ truyền cho API hỗ trợ |
| pipelines.build_pipeline(spec, config) | ExperimentSpec và toàn config | Pipeline mới với đúng sáu tên step; từ chối svd+multinomial_nb |
| evaluation.compute_metrics(y_true, y_pred) | Hai sequence int cùng độ dài | ClassificationMetrics; từ chối đầu vào rỗng/nhãn lạ |
| evaluation.evaluate_final(pipeline, split, prediction_repeats=5) | Pipeline chưa fit, DatasetSplit | Fit toàn train, đánh giá test, trả FinalEvaluation |
| experiments.load_config(path) | JSON config | dict đã kiểm tra trường, kiểu và schema_version |
| experiments.expand_experiments(config) | dict config | list ExperimentSpec; tôn trọng additional.enabled |
| experiments.cross_validate(specs, train, folds, config) | **Không có test**, fold positions dùng chung | DataFrame candidate results theo schema bên dưới |
| experiments.select_best(cv_results) | Candidate results | list ExperimentSpec thắng theo từng branch/classifier |
| experiments.save_results(...) | run_dir, config, manifest, split, CV results, selections, final results | Ghi artifacts; không ghi đè run cũ |
| experiments.run(config_path, phase, selection_path=None) | phase=cv/final | Path thư mục run đã lưu |

`run(cv)` tạo hoặc nạp split, chạy CV và xuất selection; không đánh giá test.
`run(final)` yêu cầu selection_path, kiểm tra config/fingerprint rồi evaluate_final từng spec đã chọn; không chạy tìm kiếm mới.
Mỗi phase tạo run_dir mới. Run final lưu source_selection_path và source_cv_run_id.

## 4. Cấu hình

`configs/main.json` là cấu hình đầu vào chuẩn, không phải kết quả.

- schema_version: 1.
- dataset: raw_path, processed_dir, format (chỉ `uci_tsv` trong bản đầu).
- protocol: seed, test_size, cv_folds, selection_metric=`f1_spam`, n_jobs=1.
- preprocessing: unicode_normalization, lowercase, collapse_whitespace, strip. Hàm clean_text/clean_texts nhận nguyên section qua keyword config; builder chuyển tiếp đầy đủ.
- representation: count và tfidf; key bên trong trùng tên tham số sklearn. ngram_range đọc JSON list rồi chuyển thành tuple.
- reduction: chi2.score_func, svd.algorithm/n_iter, normalizer.norm/copy. k lấy từ spec.k; random_state lấy từ protocol.seed. Không khai báo lại k/seed trong section này.
- experiments: branches, k_values, classifiers. Mỗi classifier có name, fixed_params, grid; mở rộng Cartesian product của grid theo thứ tự key đã sort.
- additional: enabled và classifiers; chỉ thêm khi enabled=true, loại tổ hợp không hợp lệ trước khi chạy và ghi quyết định trong manifest.
- output: metrics_dir, figures_dir, models_dir, save_models, prediction_repeats.
- Toàn bộ code chạy với seed trong protocol. Truyền seed cho split, CV, SVD và classifier hỗ trợ random_state; không ghi seed rải rác trong code.
- n_jobs=1 cho bản so sánh thời gian. Nếu đổi số luồng phải ghi lại và chạy lại các nhánh cần so sánh.

### Nơi đặt tham số và cách áp dụng

Chi tiết từng tham số, giai đoạn sử dụng và input/output xem [parameters.md](parameters.md).
Phần làm rõ này áp dụng cho các nhánh chính trong main.json; additional.json không được sửa trong đợt này.

- main.json là nguồn giá trị được chọn cho thực nghiệm chính. Contract mô tả ý nghĩa, ràng buộc và cách chuyển tiếp; code không tự ghi một giá trị khác.
- load_config phải kiểm tra các trường tường minh của main.json. Thiếu trường, sai kiểu hoặc key không được hỗ trợ phải báo ValueError; không dùng `.get(key, default)` để lấp thiếu một trường bắt buộc.
- Trong cấu hình chính: score_func chỉ hỗ trợ chuỗi "chi2", svd.algorithm chỉ hỗ trợ "randomized", normalizer.norm chỉ hỗ trợ "l2"; mở rộng lựa chọn phải cập nhật contract trước.
- Không có k trong fixed_params của reducer và không có C trong fixed_params classifier: k do experiments.k_values cung cấp; C do grid cung cấp.
- Classifier params = fixed_params + đúng một tổ hợp grid. Key trùng giữa hai phần là lỗi, không áp dụng quy tắc ghi đè âm thầm.
- protocol.seed là nguồn duy nhất: truyền cho splitter, CV, TruncatedSVD và LinearSVC/SVC; không truyền random_state cho MultinomialNB. Không cho random_state xuất hiện trong fixed_params/grid hoặc reduction.svd.
- Pipeline chỉ normalize sau SVD. Baseline/chi2 dùng normalize="passthrough". TF-IDF norm="l2" và normalize sau SVD là hai phép ở hai vị trí khác nhau.
- Các tham số kỹ thuật không liệt kê trong main.json/contract được phép dùng mặc định của phiên bản thư viện đã thống nhất; không tự thay chúng trong module. Không coi những giá trị đã học (vocabulary_, idf_, components_, coef_) là tham số cấu hình.
- Trước thực nghiệm chính, nhóm chốt cùng phiên bản thư viện bằng file requirements-lock.txt từ môi trường đã kiểm tra; hiện chưa tạo file khóa hoặc cài môi trường.
- Manifest phải lưu `resolved_parameters`: từng candidate_id, tên step, tên class và tham số constructor thực tế (`get_params(deep=False)` trên từng step), gồm cả các mặc định được dùng; passthrough ghi rõ là passthrough.
- Khi serialize tham số: tuple thành list, NumPy scalar thành kiểu Python; callable/type ghi tên module đầy đủ; estimator lồng nhau biểu diễn bằng class và params. Không ghi địa chỉ bộ nhớ, không dump trạng thái đã fit hoặc raw text vào resolved_parameters.
- Dùng chính config đã kiểm tra để tạo pipeline CV và pipeline final; không lấy một bộ defaults khác khi đánh giá cuối. Dual="auto" có thể chọn solver khác theo kích thước ma trận: đây là lựa chọn đã chốt, cần lưu thêm giá trị dual thực tế nếu phiên bản thư viện cung cấp để giải thích timing.

## 5. Schema kết quả

Mỗi run: `results/metrics/<run_id>/`. `run_id` dùng thời gian UTC kèm hậu tố duy nhất. Tạo thư mục bằng chế độ không ghi đè.

### cv_results.csv

Một dòng cho mỗi candidate, gồm:

```text
candidate_id,branch,classifier,k,classifier_params_json,status,error,
fold_metrics_json,mean_accuracy,mean_precision_spam,mean_recall_spam,
mean_f1_spam,std_f1_spam,cv_seconds
```

- status=`ok|invalid`. invalid có error, các thống kê tổng hợp để trống; không ghi NaN vào JSON.
- fold_metrics_json là list object có fold_index, metrics và n_features_before/n_features_after.
- classifier_params_json là object JSON, không phải biểu diễn Python dict. select_best phải đọc lại được.
- Khi tất cả candidate của một cặp branch/classifier invalid thì dừng, không bỏ qua cặp đó âm thầm.

### selection.json

Object gồm schema_version, source_cv_run_id, prepared_data_sha256, config_sha256 và selected (list ExperimentSpec dạng JSON).
`config_sha256`: SHA-256 của toàn config JSON `sort_keys=True, ensure_ascii=False, separators=(",", ":")`.
Không sửa config giữa phase cv và final; đổi config thì tạo CV run mới.

### test_results.csv và predictions.csv

Một dòng test_results cho mỗi selected spec:

```text
candidate_id,branch,classifier,k,classifier_params_json,
n_train,n_test,n_features_before,n_features_after,
accuracy,precision_spam,recall_spam,f1_spam,confusion_matrix_json,
pipeline_fit_seconds,feature_transform_seconds,classifier_predict_seconds,
pipeline_predict_seconds,total_fit_predict_seconds
```

predictions.csv: `candidate_id,sample_id,y_true,y_pred`; không cần sao chép nội dung SMS vào kết quả Git.

### Quy ước đo thời gian

- Đơn vị giây, đồng hồ `perf_counter`. Ghi thiết bị/OS/Python và phiên bản thư viện trong manifest.
- pipeline_fit_seconds: một lần fit mới toàn pipeline trên train, không gồm CV, đọc/ghi file hoặc plotting.
- feature_transform_seconds: median của `prediction_repeats` lần biến đổi test qua pipeline bỏ classifier; không fit lại.
- classifier_predict_seconds: median các lần predict trên ma trận test đã transform sẵn.
- pipeline_predict_seconds: median các lần pipeline.predict(text_test), gồm preprocess và transform.
- Warm-up một lần trước các phép đo lặp; ghi repeats trong manifest. Dùng cùng quy trình cho mọi nhánh.
- total_fit_predict_seconds = pipeline_fit_seconds + pipeline_predict_seconds; không cộng thêm transform/predict đã đo riêng vì sẽ đếm hai lần.
- Tên cột classifier training time riêng chưa có trong bản đầu; không gọi pipeline_fit_seconds là thời gian classifier. Nếu cần tách, cả nhóm bổ sung instrument và contract chung trước.
- CV search time (`cv_seconds`) tách biệt hoàn toàn với thời gian fit cuối.

### manifest.json và model

Manifest gồm schema_version, run_id, phase, created_at_utc, config snapshot + hash, split manifest,
data audit, candidate counts, invalid candidate reasons, package_versions, resolved_parameters, environment, timing_protocol và source selection (nếu phase final).
Config không có secrets. Model chỉ lưu nếu save_models=true: `models/<run_id>/<candidate_id>.joblib`, toàn pipeline đã fit.
Run cv có config.json, manifest.json, cv_results.csv, selection.json. Run final có config.json, manifest.json, test_results.csv, predictions.csv.
`save_results` nhận DatasetSplit để xuất sample_id/y_true đúng thứ tự predictions; không ghi nội dung text vào artifacts.
CV results có thể là None và selections/final list có thể rỗng khi không thuộc phase đó; chỉ ghi artifacts tương ứng với manifest.phase.

## 6. Kiểm tra khi bàn giao

- Builder trả đối tượng chưa fit; hai lần gọi không dùng chung trạng thái.
- Mỗi nhánh nhận cùng split/folds; không fit vectorizer trước CV.
- Từ chỉ xuất hiện trong test không được vào vocabulary sau fit train.
- Nhánh chi2 giữ đúng k và không âm; SVD cho đúng k rồi normalize; baseline giữ số feature.
- Metric có nhãn và thứ tự confusion matrix thống nhất.
- Dataset, config và kết quả round-trip qua file không đổi ý nghĩa; run cũ được bảo toàn.
- Một người khác chạy được pipeline nhỏ từ đầu đến cuối trước khi chạy grid đầy đủ.
