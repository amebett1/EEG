# Báo cáo Bổ sung: Chẩn đoán Thực nghiệm về Chống Rò rỉ Dữ liệu (Data Leakage) và Kiểm soát Quá khớp (Overfitting)

> **Phạm vi tài liệu:** Đây là **tài liệu kỹ thuật chi tiết bằng tiếng Việt** đi kèm Mục 4.10 của báo cáo chính thức ([`docs/EEG_Final_Report_EN.pdf`](EEG_Final_Report_EN.pdf)) và bộ slide bảo vệ ([`docs/slides/main.pdf`](slides/main.pdf)) cho môn **AIT3012 Neuroscience** (GS. Guy Nagels, VUB).  
> **Mã nguồn tái lập:** [`src/ml/leakage_overfitting_audit.py`](../src/ml/leakage_overfitting_audit.py) · **Unit test chống rò rỉ:** [`tests/test_leakage.py`](../tests/test_leakage.py) · **Dữ liệu kiểm chứng:** [`results/tables/supplementary_audit/`](../results/tables/supplementary_audit/).

**Bối cảnh thực nghiệm:** Phân loại sóng P300 đơn trial (Standard vs. Target) trên bộ dữ liệu thị giác Oddball Nencki–Symfonia (GigaDB 100990), gồm **39 đối tượng hợp lệ**, **21.878 trial** trả lời đúng (**18.927 standard — 86,51%**; **2.951 target — 13,49%**), tín hiệu 128 kênh lấy mẫu ở 250 Hz (−200 đến +1000 ms).

---

## Tóm tắt Điều hành

Để chứng minh một hệ thống học máy (ML) và học sâu (DL) không bị **rò rỉ dữ liệu (data leakage)** và **quá khớp (overfitting)** ở mức độ thuyết phục về mặt khoa học, lập luận thiết kế phải được kiểm chứng bằng **số liệu định lượng thực nghiệm** kết hợp với các **thí nghiệm phản chứng chủ động**. Báo cáo bổ sung này tổng hợp hai lớp bằng chứng:

1. **Chứng minh không có rò rỉ dữ liệu từ tập kiểm thử ngoài (Outer Test):**
   - **Kiểm tra cấu trúc & tham số (Mức 1):** Cả 5 fold test chứa 39 cá nhân hoàn toàn tách biệt (tổng giao bằng **0**); tham số chuẩn hóa biến thiên độc lập theo từng fold (**7,022–7,167 µV**); mô hình ngẫu nhiên đạt đúng mức nền lý thuyết (ROC-AUC = **0,497**, AP = **0,134** khớp tỷ lệ target **13,49%**); và luôn tồn tại khoảng chênh lệch hợp lý giữa tập thẩm định nội bộ (**ROC-AUC = 0,9861**) với tập người chưa từng thấy (**ROC-AUC = 0,9696**, chênh **−0,0165**).
   - **Thí nghiệm phản chứng chủ động (Mức 2):** Khi xáo trộn ngẫu nhiên nhãn huấn luyện qua **30 lần hoán vị (Permutation Test)** trên đúng pipeline chuẩn hóa + mô hình 402 đặc trưng, cả Shrinkage LDA và Logistic Regression đều rơi thẳng về mức ngẫu nhiên lý thuyết (**ROC-AUC = 0,4942 ± 0,0212** và **0,5041 ± 0,0172**, **p = 0,0323**; **AP = 0,1386–0,1431**). Thí nghiệm **Ablation** cố tình để rò rỉ đối tượng (`StratifiedKFold`, 39/39 người trùng nhau) chứng minh rò rỉ sẽ thổi phồng ảo hiệu năng tới **+0,022 AUC / +0,062 AP / +3,8 điểm % Balanced Accuracy** (ở Random Forest) và thu hẹp giả tạo độ lệch chuẩn giữa các fold đi **5–6 lần**.
2. **Kiểm soát quá khớp vững chắc và tổng quát hóa tốt trên người mới:**
   - Tỷ lệ cỡ mẫu đạt **3,75–3,86 trial huấn luyện cho mỗi 1 tham số** của EEGNet (**3.930 tham số**).
   - Lịch sử huấn luyện cả 5 fold cho thấy hàm mất mát validation bắt đầu bật tăng trở lại sau epoch tối ưu ở **5/5 fold** (tăng thêm **+0,0141 đến +0,0374**, trong đó `train_loss` tiếp tục giảm rõ ở **3/5 fold** là Fold 1, 2, 5 và dao động nhẹ quanh vùng bão hòa ở Fold 3, 4), nhưng trọng số đánh giá luôn được khôi phục đúng tại epoch cực tiểu trước thời điểm tách nhánh (chênh lệch mất mát `validation − training` trung bình lúc lưu chỉ **+0,0134**, so với **+0,0328** ở cuối quá trình chạy — tăng **2,44 lần**).
   - Hiệu năng kiểm thử ngoài duy trì ổn định ở **ROC-AUC = 0,970 ± 0,013** và **Balanced Accuracy = 90,3% ± 2,1%** (có **35/39 người vượt ngưỡng 0,95 AUC**), đồng thời vượt qua bài kiểm chứng 0% bấm nút với **ROC-AUC = 0,926 ± 0,015**.

---

## Phần I. Bằng chứng Định lượng Chứng minh Không có Rò rỉ Dữ liệu

### 1.1. Tách biệt tuyệt đối nhóm người tham gia qua 5 Fold kiểm định

Toàn bộ các mô hình ML truyền thống (Dummy, Shrinkage LDA, Logistic Regression, RBF SVM, Random Forest), các mô hình LDA đối chứng số kênh (12 vs. 128 kênh) và mạng EEGNet đều được đánh giá trên cùng một cấu trúc chia 5 fold tách biệt theo đối tượng (`GroupKFold(n_splits=5)`). Mỗi cá nhân chỉ xuất hiện đúng một lần ở tập kiểm thử ngoài và không xuất hiện đồng thời trong tập huấn luyện của cùng fold đó.

| Fold | Số người Huấn luyện | Số người Kiểm thử | Số người trùng nhau | Số trial Train (85%) / Val (15%) | Số trial Test | Số trial Target ở Test | Tỷ lệ Target ở Test |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 32 | 7 | **0** | 15.168 / 2.677 *(tổng 17.845)* | 4.033 | 553 | 13,71% |
| **Fold 2** | 31 | 8 | **0** | 14.967 / 2.642 *(tổng 17.609)* | 4.269 | 571 | 13,38% |
| **Fold 3** | 31 | 8 | **0** | 14.748 / 2.603 *(tổng 17.351)* | 4.527 | 613 | 13,54% |
| **Fold 4** | 31 | 8 | **0** | 14.751 / 2.604 *(tổng 17.355)* | 4.523 | 630 | 13,93% |
| **Fold 5** | 31 | 8 | **0** | 14.749 / 2.603 *(tổng 17.352)* | 4.526 | 584 | 12,90% |
| **Tổng cộng** | — | **39** | **0** | — | **21.878** | **2.951** | **13,49%** |

* **Ý nghĩa chứng minh:** Tổng số người qua 5 tập test bằng **7 + 8 + 8 + 8 + 8 = 39**, tổng số trial test bằng **21.878** (với **2.951** target), khớp 100% quy mô toàn tập dữ liệu hợp lệ mà không có bất kỳ đối tượng nào bị lặp hoặc rò rỉ giữa hai phía. Tỷ lệ lớp mục tiêu trong từng tập test dao động tự nhiên quanh mức nền chung (**12,90% – 13,93%**).

---

### 1.2. Loại trừ mẫu hoàn toàn theo hành vi tiên nghiệm, không chọn lọc theo ERP hay điểm Test

* **Tiêu chí loại duy nhất là hành vi hiểu sai nhiệm vụ (3/42 người):** Ba đối tượng bị loại (`sub-02`, `sub-14`, `sub-17`) có tỷ lệ phản hồi nhầm trước kích thích gây nhiễu (Distractor false alarm) là **90,95 ± 12,49%** (`76,54%` đến `98,77%`), cao gấp gần 10 lần mức **9,63 ± 9,28%** của 39 đối tượng còn lại — khớp với quyết định loại bỏ của tác giả bộ dữ liệu gốc.
* **Không loại thêm đối tượng vì lý do tín hiệu thần kinh yếu:** Trong 39 đối tượng được giữ lại để phân loại, kiểm định ERP 300–500 ms ghi nhận tới **17/39 người** có đỉnh P3b xuất hiện muộn sau 500 ms (508–748 ms) và chỉ **22/39 người** đáp ứng đồng thời cả ba tiêu chí vận hành tại cửa sổ 300–500 ms. Tuy nhiên, toàn bộ 17 đối tượng này đều được giữ nguyên trong 21.878 trial đánh giá ML/DL, kể cả những đối tượng khó nhất như `sub-07` (AUC = **0,863**), `sub-01` (**0,879**), `sub-32` (**0,891**) và `sub-41` (**0,894**), tạo nên dải hiệu năng thực tế từ **0,863** đến **0,999** (`sub-31`) giữa 39 người.

---

### 1.3. Bằng chứng Số liệu cho thấy Tiền xử lý, Đặc trưng và Chuẩn hóa Độc lập với Tập Test

1. **Tiền xử lý và trích xuất đặc trưng khép kín theo từng bản ghi và từng trial:**
   * Quy trình làm sạch trên toàn bộ 42 đối tượng (27.034 epoch được giữ lại) xử lý độc lập từng người: số kênh xấu được nội suy (**2,9 ± 3,4 kênh/người**), số thành phần ICA bị loại (**15,0 ± 4,7 thành phần/người**), tỷ lệ trial bị loại (**3,0 ± 7,8%**, dải 0–49,5%) và sai số đường nền còn lại sau giảm mẫu (**0,193–1,006 µV**) đều là thống kê riêng của từng cá nhân. Toàn bộ 402 đặc trưng được trích xuất trên từng epoch đơn lẻ. *(Lưu ý phạm vi: ICA và lọc FIR được khớp trên toàn bộ bản ghi offline của mỗi cá nhân — không gây rò rỉ xuyên cá nhân khi chia `GroupKFold`, nhưng hệ thống đánh giá là bài toán cross-subject offline chứ chưa phải BCI trực tuyến từng trial).*
2. **Bằng chứng định lượng về chuẩn hóa độc lập trên từng Fold (Hình 2C):**
   * Đối với EEGNet, độ lệch chuẩn toàn cục dùng để chia chuẩn hóa đầu vào được ước lượng riêng trên tập tối ưu của từng fold và thay đổi rõ rệt qua cả 5 fold:
     * **Target vs. Standard:** Fold 1 = **7,083 µV**; Fold 2 = **7,048 µV**; Fold 3 = **7,022 µV**; Fold 4 = **7,167 µV**; Fold 5 = **7,164 µV** (biên độ biến thiên **0,145 µV**).
     * **Distractor vs. Standard:** Fold 1 = **7,091 µV**; Fold 2 = **7,068 µV**; Fold 3 = **7,031 µV**; Fold 4 = **7,182 µV**; Fold 5 = **7,181 µV** (biên độ biến thiên **0,151 µV**).
   * Đối với ML truyền thống, `StandardScaler` nằm trực tiếp bên trong `sklearn.pipeline.Pipeline` (được kiểm chứng bằng unit test trong [`tests/test_leakage.py`](../tests/test_leakage.py)).
3. **Không dùng bảng xếp hạng đặc trưng toàn tập để lọc biến:**
   * Dù bước phân tích thăm dò toàn tập chỉ ra chỉ **32/402 đặc trưng** đạt sức mạnh ≥ 0,70 và **156/402** đạt ≥ 0,60 (cao nhất: `Pz_p3b_mean` đạt **0,836**), toàn bộ **402/402 đặc trưng** đều được giữ nguyên đưa vào CV. Tương tự, đối chứng LDA dùng nguyên vẹn **144** hoặc **1.536** đặc trưng khung 100 ms mà không chọn lọc biến hay tinh chỉnh siêu tham số.

---

### 1.4. Kiểm chứng Phản chứng qua Baseline Ngẫu nhiên & Chênh lệch Validation–Test

1. **Bộ phân loại ngẫu nhiên (Dummy Baseline):** Trên đúng ma trận đặc trưng và 5 fold, mô hình ngẫu nhiên phân tầng cho Balanced Accuracy **0,497 ± 0,005**, ROC-AUC **0,497 ± 0,005**, AP **0,134 ± 0,004** (khớp tỷ lệ target thực tế **0,1349**), Sensitivity **0,127 ± 0,009** và Specificity **0,867 ± 0,002**.
2. **Khoảng cách có hệ thống giữa Validation nội bộ và Outer Test (Hình 2A):**
   * Trong từng fold, tập validation 15% dùng cho dừng sớm chứa các trial tách ngẫu nhiên từ cùng nhóm 31–32 người huấn luyện, còn tập outer test là 7–8 người mới hoàn toàn.
   * **Tác vụ Target:** Validation ROC-AUC = **0,9861 ± 0,0023** (Balanced Accuracy **0,9435 ± 0,0112**) so với Outer Test ROC-AUC = **0,9696 ± 0,0131** (Balanced Accuracy **0,9033 ± 0,0214**), chênh lệch **−0,0165 AUC** và **−0,0402 Balanced Accuracy**.
   * **Tác vụ Distractor:** Validation ROC-AUC = **0,9516 ± 0,0049** so với Outer Test ROC-AUC = **0,9264 ± 0,0154** (chênh lệch **−0,0252 AUC**).
   * *Ghi nhận minh bạch giới hạn nội bộ:* Hai bước nội bộ nằm hoàn toàn bên trong tập train — tách validation theo trial của EEGNet và hiệu chỉnh xác suất Platt của RBF SVM — chưa tách theo nhóm người; tuy không làm rò rỉ dữ liệu kiểm thử ngoài, khoảng tụt lớn hơn tại Fold 5 (**−0,0407 AUC**) minh họa rõ việc tách validation theo người (`GroupShuffleSplit`) là hướng cải tiến hợp lý cho các phiên bản sau.

![So sánh Validation vs Outer Test, phân bố 39 đối tượng và hệ số chuẩn hóa từng fold](figures/fig2_validation_vs_test_and_subjects.png)
*Hình 2: (A) Chênh lệch tự nhiên giữa validation nội bộ và outer test trên người mới ở 5 fold; (B) Phân bố ROC-AUC ngoài mẫu trên toàn bộ 39 người chưa từng gặp (35/39 vượt ngưỡng 0,95; giữ nguyên toàn bộ ca khó như `sub-07`); (C) Tham số chuẩn hóa độ lệch chuẩn toàn cục biến thiên độc lập theo từng fold huấn luyện.*

---

### 1.5. Thí nghiệm Phản chứng Chủ động (Mức 2): Permutation Test & Leakage Ablation

Để kiểm chứng mạnh hơn cả các thống kê mô tả ở Mức 1, chúng tôi thực hiện hai thí nghiệm chủ động trên toàn bộ ma trận **21.878 trial × 402 đặc trưng** ([`src/ml/leakage_overfitting_audit.py`](../src/ml/leakage_overfitting_audit.py)):

#### A. Kiểm tra Xáo trộn Nhãn Huấn luyện (Training-Label Randomisation Check, N = 30)

Trong mỗi lượt thử trên ma trận 402 đặc trưng đã trích xuất, nhãn `y_train` của từng fold huấn luyện bị đảo ngẫu nhiên trong khi nhãn kiểm thử `y_test` giữ nguyên, sau đó toàn bộ `Pipeline(StandardScaler → Classifier)` được huấn luyện lại từ đầu trên cả 5 fold `GroupKFold`. Đây là bài kiểm tra hợp lý (pipeline sanity check) để xác nhận bộ chuẩn hóa và phân loại rơi về mức ngẫu nhiên khi phá vỡ liên kết nhãn huấn luyện *(lưu ý phạm vi: phép kiểm tra này chạy trên bảng đặc trưng cố định và không kiểm định trực tiếp EEGNet hay lịch sử chọn cửa sổ đặc trưng trước đó)*.

| Mô hình (402 đặc trưng, 5-fold GroupKFold) | Số lần xáo trộn (N) | Null ROC-AUC (Mean ± SD) | Dải Null ROC-AUC [Min, Max] | Observed ROC-AUC | Tỷ lệ vượt mức quan sát | Null AP (Mean ± SD) | Observed AP | Null Bal. Acc. (Mean ± SD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shrinkage LDA** | 30 | **0,4942 ± 0,0212** | [0,4586, 0,5431] | **0,9469** | **0/30** *(empirical 1/31 = 0,0323)* | **0,1386 ± 0,0077** | **0,7908** | 0,5001 ± 0,0005 |
| **Logistic Regression** | 30 | **0,5041 ± 0,0172** | [0,4602, 0,5353] | **0,9462** | **0/30** *(empirical 1/31 = 0,0323)* | **0,1431 ± 0,0070** | **0,7907** | 0,5040 ± 0,0114 |

* **Kết luận:** Khi phá vỡ mối liên hệ với nhãn huấn luyện trong từng fold, hiệu năng của pipeline rơi về đúng mức ngẫu nhiên lý thuyết (**ROC-AUC ≈ 0,500**, **Balanced Accuracy ≈ 0,500**, **AP ≈ 0,139–0,143** sát tỷ lệ lớp **0,135**), với **0/30** lượt thử tiến gần mức quan sát. Kết quả này củng cố tính đúng đắn của bước khớp chuẩn hóa và phân loại bên trong từng fold.

#### B. Thí nghiệm Mô phỏng Rò rỉ (Leakage Ablation: GroupKFold vs. Global Scaler vs. StratifiedKFold)

Chúng tôi so sánh trực tiếp 3 kịch bản đánh giá trên cùng dữ liệu 39 người để đo chính xác mức độ "thổi phồng ảo" nếu vi phạm nguyên tắc tách người hoặc chuẩn hóa ngoài fold:

| Mô hình | Kịch bản kiểm định | Số người trùng Train/Test | Balanced Accuracy (Mean ± SD) | ROC-AUC (Mean ± SD) | AP / PR-AUC (Mean ± SD) | Chênh lệch so với bản sạch ($\Delta$ AUC / $\Delta$ AP / $\Delta$ BAcc) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Shrinkage LDA** | **GroupKFold (chuẩn, scaler trong fold)** | **0** | 0,8149 ± 0,0600 | 0,9469 ± 0,0222 | 0,7908 ± 0,0751 | Mốc chuẩn |
| **Shrinkage LDA** | GroupKFold + scaler toàn cục trước chia | 0 | 0,8149 ± 0,0600 | 0,9469 ± 0,0222 | 0,7908 ± 0,0751 | +0,0000 / +0,0000 / +0,0000 |
| **Shrinkage LDA** | *StratifiedKFold (rò rỉ theo người)* | **39** | **0,8303 ± 0,0070** | **0,9545 ± 0,0035** | **0,8124 ± 0,0167** | **+0,0076 / +0,0216 / +0,0153** |
| **Logistic Regression** | **GroupKFold (chuẩn, scaler trong fold)** | **0** | 0,8746 ± 0,0368 | 0,9462 ± 0,0206 | 0,7908 ± 0,0725 | Mốc chuẩn |
| **Logistic Regression** | GroupKFold + scaler toàn cục trước chia | 0 | 0,8745 ± 0,0367 | 0,9463 ± 0,0206 | 0,7909 ± 0,0724 | +0,0001 / +0,0001 / −0,0001 |
| **Logistic Regression** | *StratifiedKFold (rò rỉ theo người)* | **39** | **0,8981 ± 0,0059** | **0,9583 ± 0,0036** | **0,8188 ± 0,0110** | **+0,0121 / +0,0280 / +0,0234** |
| **Random Forest** | **GroupKFold (chuẩn, không cần scaler)** | **0** | 0,6385 ± 0,0409 | 0,9066 ± 0,0248 | 0,6525 ± 0,0456 | Mốc chuẩn |
| **Random Forest** | *StratifiedKFold (rò rỉ theo người)* | **39** | **0,6763 ± 0,0081** | **0,9282 ± 0,0049** | **0,7148 ± 0,0292** | **+0,0217 / +0,0623 / +0,0379** |

*(Ghi chú kỹ thuật nhỏ: ở lượt chạy ablation độc lập, Balanced Accuracy bản chuẩn của Logistic Regression là `0,8746` so với `0,8751` trong `baseline_metrics.csv` do sai số hội tụ nhỏ của bộ giải L-BFGS; ROC-AUC và AP trùng khớp tới 4–5 chữ số thập phân).*

**Hai phát hiện khoa học đắt giá từ thí nghiệm Ablation (Hình 3):**
1. **Rò rỉ đối tượng (`StratifiedKFold`) mới là nguồn sai lệch nghiêm trọng nhất — và làm tăng ảo mạnh nhất ở mô hình phi tuyến dung lượng cao:** Trong khi chuẩn hóa toàn cục trên tập đặc trưng đã ổn định hầu như không đổi điểm (`Δ ≤ 0,0001`), việc cho cùng một cá nhân xuất hiện ở cả train và test làm tăng ảo **+0,022 AUC, +0,062 AP và +3,79 điểm % Balanced Accuracy** ở Random Forest — cao gấp gần **3 lần** mức tăng ảo ở Shrinkage LDA (**+0,008 AUC, +0,022 AP**), do mô hình phi tuyến dễ ghi nhớ dấu vân tay nền EEG của từng cá nhân.
2. **Rò rỉ đối tượng còn tạo ra ảo giác ổn định giả tạo:** Độ lệch chuẩn ROC-AUC qua 5 fold bị co hẹp giả tạo đi **5 đến 6 lần** (LDA: `0,0222 → 0,0035`; Logistic Regression: `0,0206 → 0,0036`; Random Forest: `0,0248 → 0,0049`) vì biến thiên giữa các cá nhân mới đã bị xóa nhòa khi mọi người đều có mặt trong cả 5 fold. Điều này khẳng định việc nhóm kiên quyết áp dụng `GroupKFold` là bắt buộc để báo cáo độ tổng quát hóa trung thực.

![Kết quả thực nghiệm Mức 2: Kiểm định hoán vị 30 lần và Ablation GroupKFold vs StratifiedKFold](figures/fig3_level2_permutation_and_ablation.png)
*Hình 3: (A) Phân bố điểm trên 30 lần hoán vị nhãn nằm gọn quanh mức ngẫu nhiên (`0,500` AUC và `0,135` AP), tách biệt hoàn toàn với hiệu năng thực tế (`0,947/0,946` AUC, `0,791` AP); (B) Rò rỉ đối tượng trong `StratifiedKFold` thổi phồng ảo cả AUC lẫn AP và thu hẹp giả tạo sai số giữa các fold, đặc biệt rõ ở Random Forest.*

---

## Phần II. Bằng chứng Thực nghiệm về Kiểm soát Quá khớp (Overfitting Mitigation) và Khái quát hóa

### 2.1. Vai trò của Kiểm thử Độc lập và Cân bằng Tham số – Dữ liệu

Việc không sử dụng dữ liệu test để chọn siêu tham số hay tinh chỉnh ngưỡng phân loại `0,5` đảm bảo kết quả kiểm thử là phép đo không thiên lệch về khả năng tổng quát hóa sang người mới. Các cơ chế kiểm soát trực tiếp quá khớp nằm ở cấu trúc tham số tinh gọn, chính quy hóa (Dropout 0,5; ràng buộc Max-Norm không gian 1,0 và phân loại 0,25; co ma trận hiệp phương sai Ledoit–Wolf cho LDA; phạt L2 cho Logistic Regression và SVM) kết hợp với dừng sớm (Early Stopping).

* **Tỷ lệ dữ liệu trên tham số:** Với **3.930 tham số huấn luyện** trong EEGNet và **14.748 – 15.168 trial** tối ưu ở mỗi fold, mạng duy trì tỷ lệ **3,75 đến 3,86 mẫu huấn luyện trên mỗi 1 tham số**. *(Tuy nhiên, như báo cáo chính đã nhấn mạnh, số tham số nhỏ tự nó chưa đủ để chứng minh không quá khớp; bằng chứng quyết định phải đến từ đường cong học, hiệu năng trên người mới và bài đối chứng không bấm nút ở các mục dưới).*
* **Kiểm chứng chống quá khớp khi tăng gấp 10 lần số chiều ở ML:** Khi tăng số đặc trưng đầu vào của Shrinkage LDA từ **144 đặc trưng** (12 kênh × 12 khung 100 ms) lên **1.536 đặc trưng** (128 kênh × 12 khung 100 ms), hiệu năng trên người mới không bị suy giảm mà tăng đều trên mọi thước đo: ROC-AUC **0,937 → 0,949 (+0,012)**, AP **0,774 → 0,821 (+0,047)**, và Balanced Accuracy **0,804 → 0,830 (+2,6 điểm %)**.

---

### 2.2. Bằng chứng từ Đường cong Mất mát Huấn luyện vs. Validation qua 5 Fold

Bảng dưới đây ghi nhận diễn biến thực nghiệm của hàm mất mát trên tập huấn luyện (`train_loss`, ghi nhận theo trung bình batch ở chế độ `train()` có Dropout đang hoạt động), tập thẩm định (`val_loss`, đánh giá ở chế độ `eval()`), và chỉ số `ROC-AUC` qua cả 5 fold của tác vụ chính **Target vs. Standard** (giới hạn tối đa 50 epoch, ngưỡng dừng sớm patience = 15, tiêu chí cập nhật checkpoint `val_loss < best_loss − 1e−4`):

| Fold | Epoch 1 (`train` / `val` loss) | Epoch lưu tốt nhất / Tổng chạy | `train_loss` tại epoch lưu → cuối | `val_loss` tại epoch lưu → đỉnh tăng lại (cuối) | Chênh `val − train` lúc lưu → cuối | `val_AUC` tại epoch lưu | `Outer-Test ROC-AUC` | Chênh `Test − Val AUC` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 0,3883 / 0,2906 | **39 / 50** | 0,1326 → 0,1207 | **0,1372** → **0,1637** *(0,1424)* | +0,0046 → +0,0217 | 0,9872 | **0,9709** | −0,0162 |
| **Fold 2** | 0,4022 / 0,3013 | **41 / 50** | 0,1352 → 0,1327 | **0,1685** → **0,2059** *(0,1995)* | +0,0333 → +0,0668 | 0,9839 | **0,9808** | −0,0031 |
| **Fold 3** | 0,3982 / 0,2848 | **48 / 50** | 0,1300 → 0,1347 | **0,1367** → **0,1508** *(0,1400)* | +0,0066 → +0,0053 | 0,9884 | **0,9743** | −0,0140 |
| **Fold 4** | 0,4196 / 0,3084 | **38 / 50** | 0,1434 → 0,1479 | **0,1640** → **0,1804** *(0,1736)* | +0,0206 → +0,0257 | 0,9835 | **0,9750** | −0,0085 |
| **Fold 5** | 0,3854 / 0,2691 | **32 / 47** *(Dừng sớm)* | 0,1413 → 0,1221 | **0,1433** → **0,1683** *(0,1667)* | +0,0020 → +0,0446 | 0,9877 | **0,9470** | −0,0407 |
| **Trung bình** | — | — | — | — | **+0,0134 → +0,0328** | **0,9861** | **0,9696** | **−0,0165** |

![Đường cong mất mát huấn luyện và thẩm định EEGNet qua 5 fold cho cả hai tác vụ](figures/fig1_eegnet_learning_curves.png)
*Hình 1: Đường cong `train_loss` và `val_loss` của EEGNet-8,2 trên 5 fold cho cả tác vụ chính Target vs. Standard (hàng trên) và đối chứng Distractor vs. Standard 0% bấm nút (hàng dưới). Chấm đỏ và vạch đứt đứng đánh dấu epoch khôi phục trọng số tối ưu; vùng tô hồng là giai đoạn sau cực tiểu khi `val_loss` bật tăng trở lại.*

**Các bằng chứng định lượng rút ra từ lịch sử huấn luyện (Hình 1):**
1. **Khống chế đúng điểm chớm quá khớp ở cả 5/5 fold:** Từ epoch 1 đến epoch tốt nhất, cả `train_loss` (giảm từ ~0,40 xuống **0,130–0,143**) và `val_loss` (giảm từ ~0,29 xuống **0,137–0,169**) đều cùng hạ sâu. Sau epoch cực tiểu, `val_loss` **bật tăng trở lại ở tất cả 5/5 fold** (tăng thêm **+0,0141 đến +0,0374**, đạt đỉnh cục bộ 0,1508–0,2059), trong khi `train_loss` tiếp tục giảm rõ ở **3/5 fold** (Fold 1, 2, 5) và dao động quanh vùng bão hòa ở Fold 3, 4 — khiến chênh lệch trung bình `val − train loss` tăng **2,44 lần** từ **+0,0134** lên **+0,0328**.
2. **Dừng sớm thực tế và khôi phục trạng thái trước khi tách nhánh:** Fold 5 dừng sớm tự động ở **epoch 47** (15 epoch sau đỉnh tối ưu tại epoch 32). Ở cả 5/5 fold, trọng số dùng đánh giá trên tập test đều được nạp lại từ đúng các epoch cực tiểu (**39, 41, 48, 38, 32**), nơi khoảng cách `val − train` rất nhỏ (**+0,0020 đến +0,0333**).
3. **Tái lập hiện tượng trên tác vụ đối chứng Distractor vs. Standard:** Có **3/5 fold dừng sớm trước trần 50 epoch** (Fold 3 dừng ở epoch 46, Fold 4 ở epoch 42, Fold 5 ở epoch 37), và cả **5/5 fold** đều có `train_loss` tiếp tục giảm trong khi `val_loss` bật tăng sau các epoch tối ưu (**46, 38, 31, 27, 22**; chênh lệch `val − train` tăng **2,59 lần** từ **+0,0156** lên **+0,0405**).

---

### 2.3. Bằng chứng Tổng quát hóa trên Toàn đoàn hệ 39 Đối tượng

| Mô hình | Số chiều / Đầu vào | Balanced Accuracy (Fold mean) | ROC-AUC (Fold mean) | AP / PR-AUC (Fold mean) | Sensitivity / Specificity | OOF Gộp (BAcc / AUC / AP) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Dummy** *(ngẫu nhiên)* | 402 đặc trưng | 0,497 ± 0,005 | 0,497 ± 0,005 | 0,134 ± 0,004 | 0,127 / 0,867 | 0,497 / 0,497 / 0,134 |
| **Random Forest** | 402 đặc trưng | 0,638 ± 0,041 | 0,907 ± 0,025 | 0,652 ± 0,046 | 0,289 / 0,988 | 0,639 / 0,900 / 0,637 |
| **RBF SVM** | 402 đặc trưng | 0,799 ± 0,056 | 0,946 ± 0,016 | 0,791 ± 0,045 | 0,625 / 0,973 | 0,800 / 0,942 / 0,779 |
| **Shrinkage LDA** | 402 đặc trưng | 0,815 ± 0,060 | 0,947 ± 0,022 | 0,791 ± 0,075 | 0,659 / 0,971 | 0,816 / 0,942 / 0,779 |
| **Logistic Regression** | 402 đặc trưng | 0,875 ± 0,037 | 0,946 ± 0,021 | 0,791 ± 0,073 | 0,842 / 0,909 | 0,876 / 0,942 / 0,780 |
| **LDA (12 kênh bins)** | 144 đặc trưng | 0,804 ± 0,045 | 0,937 ± 0,025 | 0,774 ± 0,072 | 0,635 / 0,973 | 0,806 / 0,935 / 0,768 |
| **LDA (128 kênh bins)** | 1.536 đặc trưng | 0,830 ± 0,054 | 0,949 ± 0,022 | 0,821 ± 0,059 | 0,682 / 0,977 | 0,831 / 0,947 / 0,819 |
| **EEGNet (Target)** | 128 × 301 epoch | **0,903 ± 0,021** | **0,970 ± 0,013** | **0,865 ± 0,045** | **0,880 / 0,927** | **0,904 / 0,968 / 0,853** |
| **EEGNet (Distractor)** | 128 × 301 epoch | 0,855 ± 0,020 | 0,926 ± 0,015 | 0,745 ± 0,048 | 0,824 / 0,886 | 0,854 / 0,925 / 0,733 |

* **Độ ổn định cao qua 5 nhóm người test khác nhau:** Độ lệch chuẩn ROC-AUC của EEGNet chỉ **0,013** (biên độ 0,947–0,981), Balanced Accuracy chỉ **0,021** (0,878–0,927).
* **Nhất quán trên từng cá nhân (Hình 2B):** EEGNet đạt ROC-AUC trung bình cá nhân **0,975 ± 0,033** (trung vị **0,985**; **35/39 người vượt 0,95**), vượt trội so với cả LDA và Logistic Regression trên cùng **35/39 người** (trung vị mức tăng **+0,023 AUC**, Wilcoxon $p = 5,0 \times 10^{-10}$ và $p = 3,2 \times 10^{-10}$).

---

### 2.4. Bằng chứng Sinh lý — Kháng "Học vẹt Nhiễu" hay Chỉ Học Phản xạ Bấm nút

1. **Bản đồ độ nhạy (Saliency) ngoài tập Test bám đúng khung thời gian P300:** Tính riêng trên **2.951 trial target thuộc 5 tập outer test**, độ nhạy của EEGNet tập trung **40,7%** tổng khối lượng vào cửa sổ **300–600 ms** (gấp **1,61 lần** mật độ đều **25,25%** = 76/301 mẫu), đạt đỉnh tại **504 ms** và tương quan không gian toàn epoch **r = 0,253** với hiệu ứng ERP ngoài mẫu (**0,203** trong 300–600 ms; biên độ 5 fold: 0,057–0,289).
2. **Thử nghiệm kiểm soát 0% bấm nút (Distractor vs. Standard):** Trên **21.748 trial** (2.821 distractor, 18.927 standard) mà cả hai lớp đều có **0% phản ứng bấm nút**, EEGNet trên đúng 5 nhóm người test cũ vẫn đạt **ROC-AUC = 0,926 ± 0,015**, **Balanced Accuracy = 0,855 ± 0,020** và **AP = 0,745 ± 0,048** (gấp **5,74 lần** tỷ lệ nền 13,0%), tập trung **43,9%** saliency trong 300–600 ms (đỉnh 524 ms). Dù tác vụ Target vẫn có nhạy cảm vùng vận động trái (C1, FCC3h, C3), kết quả **0,926 AUC** khi hoàn toàn không có hành vi bấm nút khẳng định mạng học được tín hiệu phân biệt kích thích hiếm có tính tổng quát xuyên cá nhân.

---

## Phần III. Kết luận Tổng hợp & Hướng dẫn Tái lập

1. **Về Kiểm soát Rò rỉ Dữ liệu (Data Leakage):** Tách biệt **0 người trùng lặp** qua 5 fold outer test, tham số chuẩn hóa khớp riêng trong từng fold (**7,022–7,167 µV**), kiểm chứng Dummy khớp nền lý thuyết (**0,497 AUC / 0,134 AP**), giữ nguyên toàn bộ **17/39 ca đỉnh muộn** và **402/402 đặc trưng**, cùng hai thực nghiệm chẩn đoán (**30 lượt xáo trộn `y_train` rơi về 0,494–0,504 AUC**; **ablation `StratifiedKFold` định lượng rõ mức tăng ảo lên tới +0,062 AP và thu hẹp độ lệch chuẩn SD giữa các fold đi 5–6 lần**) xác nhận tập kiểm thử ngoài được cô lập khỏi quá trình huấn luyện mô hình có giám sát.
2. **Về Kiểm soát Quá khớp & Tổng quát hóa (Overfitting & Generalisation):** Khôi phục checkpoint tại mức `val_loss` cực tiểu trước giai đoạn `val_loss` bật tăng trở lại ở **5/5 fold** (chênh lệch mất mát ghi nhận lúc lưu **+0,0134** so với **+0,0328** ở cuối quá trình chạy; dừng sớm tự động ở 1/5 fold Target và 3/5 fold Distractor), Shrinkage LDA tăng đều khi mở rộng **144 → 1.536 đặc trưng**, duy trì hiệu năng ổn định trên **35/39 người mới (> 0,95 AUC; trung bình 0,970 ± 0,013 qua 5 fold)** và đạt **0,926 AUC** ở đối chứng 0% bấm nút cho thấy cơ chế dừng sớm hạn chế sự suy giảm ở các epoch cuối và hỗ trợ khả năng tổng quát hóa xuyên cá nhân trong phạm vi bộ dữ liệu.

### Lệnh tái lập độc lập (chỉ cần CPU, không ghi đè báo cáo chính)

```bash
# Chạy toàn bộ kiểm chứng Mức 1 + thực nghiệm Mức 2 (Permutation Test & Leakage Ablation) và vẽ 3 biểu đồ
python -m src.ml.leakage_overfitting_audit --n-permutations 30

# Chạy toàn bộ 15 unit test (gồm 4 test chống rò rỉ mới trong tests/test_leakage.py)
python -m unittest discover -s tests -v
```
