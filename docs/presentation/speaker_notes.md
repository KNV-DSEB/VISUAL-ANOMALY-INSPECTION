# Speaker Notes & Q&A Playbook — 15-Minute Presentation (5 Parts)

Tài liệu hướng dẫn thuyết trình chi tiết dùng chung cho cả 2 bộ slide tiếng Anh:
- **Style 2 (Academic CVPR/IEEE Minimalist):** [`deck_style2_academic_ieee.html`](deck_style2_academic_ieee.html)
- **Style 4 (Editorial Swiss Grid):** [`deck_style4_editorial_swiss.html`](deck_style4_editorial_swiss.html)
- **Báo cáo tham chiếu chính thức:** [`docs/final_report/ieee_latex/main.tex`](../final_report/ieee_latex/main.tex)

---

## 1. Tóm tắt chia 5 Part (Tổng 15 phút — Tự chọn người phụ trách)

Mỗi thành viên nhận **1 Part (~3 phút)** sao cho tổng thời gian trình bày chính xác quanh **15 phút**, giữ nhịp nhanh–gọn–rõ luận điểm và bám sát 5 tiêu chí Rubric chấm điểm:

| Part | Thời lượng | Slides | Tiêu đề & Trọng tâm nội dung | Tiêu chí Rubric ăn điểm mạnh nhất |
|---|---:|---|---|---|
| **Part 1** | **0:00 – 3:00** *(~3 phút)* | **Slides 1–3** | **Problem Formulation, MVTec AD & Zero-Leakage Controls:** Bối cảnh thiếu mẫu lỗi, 3 câu hỏi nghiên cứu **RQ1–RQ3 / H1–H3**, 5 categories (`1,267` normal train/val, `584` test), chia 80/20 normal-only và cơ chế chống rò rỉ dữ liệu test. | Thiết kế thực nghiệm, controls & tính đúng đắn (**25%**) |
| **Part 2** | **3:00 – 6:00** *(~3 phút)* | **Slides 4–6** | **Three Unsupervised Paradigms & Core Benchmark (RQ1):** Cơ chế 3 mô hình (`Autoencoder`, `One-Class SVM`, `PatchCore / Refined`), ý nghĩa chỉ số `Pixel PRO`, bảng so sánh tổng thể (`0.9702` AUROC / `0.9291` PRO), phân tích sập per-category (`carpet`, `screw`) + gallery định vị. | Kiến thức CV (**20%**) + Mức độ triển khai (**25%**) |
| **Part 3** | **6:00 – 9:00** *(~3 phút)* | **Slides 7–8** | **Methodological Audits — Preprocessing & Threshold Validity (RQ2):** **Audit 1** kiểm định cắt mép mask (`0/403` mất trắng, `10.67%` cắt viền); **Audit 2** bootstrap `B=1,000` phơi bày phương sai `P95` (`σ ≈ 20%` trên `screw`/`transistor`) & đánh đổi `P90 vs P95` theo chi phí nhà máy. | Controls & tính đúng đắn (**25%**) + Phân tích kết quả (**15%**) |
| **Part 4** | **9:00 – 12:00** *(~3 phút)* | **Slides 9–10** | **Few-Shot Reference Diversity (RQ3) & Reproducibility:** **Audit 3** chứng minh ở `N=10` (`7,840` patch/category), đa dạng tư thế (`L2 dispersion`, `5-NN radius`) quyết định hiệu năng chứ không phải số lượng patch thô (`screw` sập `-0.3691`); kiến trúc `configs → src → 19 pytest → Colab/HF`. | Phân tích kết quả (**15%**) + Reproducibility (**15%**) |
| **Part 5** | **12:00 – 15:00** *(~3 phút)* | **Slides 11–12** + **Live Demo** | **Live Gradio Demo (~2 phút) + Limitations & Conclusion (~1 phút):** Demo trực tiếp **Tab 2 (3-Method Arena)** & **Tab 3 (Cost Simulator)**; chốt **5 hạn chế trung thực**, **4 hướng khắc phục** và mở Q&A (**Backup Slides 13–15**). | Báo cáo, demo (**15%**) + Nhận diện hạn chế (**15%**) |

### Mẹo điều phối nhanh cho 5 người khi lên bục
- **Phím tắt điều khiển slide HTML:** `←` / `→` (hoặc `Space`) để chuyển slide, `F` vào toàn màn hình, `T` ẩn/hiện thanh công cụ trên cùng, `G` mở lưới 15 slide (cực tiện lúc Q&A nhảy thẳng sang Backup Slides `13–15`).
- **Quy tắc chuyển lượt mượt:** Kết thúc mỗi Part luôn có một câu nối tự nhiên sang người kế tiếp (đã viết sẵn cuối mỗi Part bên dưới) để không bị khoảng lặng khi đổi mic.
- **Chuẩn bị Live Demo trước giờ thuyết trình:** Mở sẵn tab trình duyệt chạy Gradio ([`demo/app.py`](../../demo/app.py) local hoặc link Hugging Face Space), chạy thử 1 lượt trước giờ lên bảng để cache model sẵn trên RAM/GPU, và chuẩn bị sẵn ảnh chụp/video ngắn dự phòng nếu phòng chiếu mất mạng.

---

## 2. Speaker Notes chi tiết từng Slide (Slides 1–12)

---

### PART 1 — Problem, Dataset & Zero-Leakage Controls *(0:00 – 3:00 | ~3 phút)*

#### Slide 1 — Title & Overview *(0:00 – 0:30 | ~30s)*
- **Mục tiêu:** Chào thầy, giới thiệu tên đề tài, 3 con số đinh và lộ trình 5 phần để thầy nắm ngay bức tranh tổng thể.
- **Lời dẫn gợi ý:**
  > "Em xin đại diện nhóm trình bày đồ án cuối kỳ môn Computer Vision, Topic 2: *Automated Visual Quality Inspection with Few Defect Samples* trên bộ dữ liệu chuẩn công nghiệp MVTec AD. Thay vì chỉ chạy một bảng benchmark đơn thuần, nhóm em triển khai công bằng 3 hướng tiếp cận chỉ huấn luyện trên ảnh normal, đạt `0.9702` Image AUROC và `0.9291` Pixel PRO với PatchCore, đồng thời thực hiện 3 kiểm định sâu về tiền xử lý, độ ổn định ngưỡng và độ đa dạng ít mẫu. Bài trình bày dài 15 phút gồm 5 phần như lộ trình trên màn hình."
- **Số liệu cần nhấn:** `0.9702 Image AUROC`, `0.9291 Pixel PRO`, `3 Methodological Audits`, `0% Test Leakage`.
- **Chuyển slide:** "Đầu tiên, vì sao bài toán kiểm định công nghiệp buộc phải đi theo hướng unsupervised và nhóm đặt ra những câu hỏi nghiên cứu nào?"

#### Slide 2 — Why Unsupervised Inspection & Three Research Questions *(0:30 – 1:40 | ~1 phút 10s)*
- **Mục tiêu:** Nêu 3 rào cản thực tế của supervised learning và giới thiệu cấu trúc khoa học **RQ1–RQ3 / H1–H3**.
- **Lời dẫn gợi ý:**
  > "Trong dây chuyền nhà máy thực tế, có 3 lý do khiến bài toán phân loại hay object detection có giám sát truyền thống gặp khó: thứ nhất là **thiếu nhãn lỗi trầm trọng** — ảnh sản phẩm đạt chuẩn (`good`) có hàng nghìn tấm mỗi ngày nhưng ảnh lỗi kèm mặt nạ pixel rất hiếm; thứ hai là **tính chất open-set** — lỗi mới như vết xước siêu nhỏ, lệch chân linh kiện hay lỗi dệt xuất hiện bất ngờ ngoài tập nhãn đóng; và thứ ba, hệ thống thực tế cần **định vị chính xác vùng lỗi** kèm một **ngưỡng quyết định hiệu chỉnh hoàn toàn trên ảnh bình thường**, tuyệt đối không nhìn trộm tập test.
  >
  > Để vượt ra ngoài việc so sánh điểm trung bình, nhóm đặt ra **3 câu hỏi nghiên cứu (RQ1–RQ3)** cùng giả thuyết tương ứng:
  > - **RQ1:** Sự đánh đổi giữa độ chính xác, định vị và chi phí triển khai của 3 hướng (*Autoencoder*, *One-Class SVM*, *PatchCore*).
  > - **RQ2:** Liệu phép cắt giữa `256→224` tiêu chuẩn có làm mất vùng lỗi ở biên hay không, và ngưỡng phân vị `P95` trên tập validation nhỏ (~50 ảnh) có ổn định bằng `P90` không.
  > - **RQ3:** Khi giảm xuống chỉ còn `N = 10` ảnh normal, điều gì thực sự giúp PatchCore giữ phong độ — do bản thân mỗi ảnh sinh ra nhiều patch hay do độ phủ đa dạng tư thế của tập tham chiếu?"
- **Điểm nhấn Rubric:** Cho thấy nhóm làm nghiên cứu có giả thuyết (RQ/H) rõ ràng chứ không chạy code mù quáng.
- **Chuyển slide:** "Để trả lời công bằng cả 3 câu hỏi này, bước đầu tiên là thiết kế một giao thức dữ liệu chống rò rỉ tuyệt đối."

#### Slide 3 — MVTec AD Benchmark & Zero-Test-Leakage Controls *(1:40 – 3:00 | ~1 phút 20s)*
- **Mục tiêu:** Trình bày 5 categories đại diện, cấu trúc chia tập `1,267` train/val normal + `584` test, và 4 nguyên tắc kiểm soát rò rỉ.
- **Lời dẫn gợi ý:**
  > "Nhóm chọn **5 categories** trong MVTec AD đại diện cho 4 nhóm thách thức khác nhau: `bottle` (vật thể cứng đối xứng), `carpet` (bề mặt sợi dệt ngẫu nhiên), `leather` (da thuộc đồng nhất), `screw` (chi tiết nhỏ xoay 360 độ) và `transistor` (linh kiện điện tử dễ lỗi cấu trúc). Tổng cộng có **1,267 ảnh normal** dùng cho train/val và **584 ảnh test** (gồm **181 ảnh good** và **403 ảnh lỗi**).
  >
  > Để đảm bảo tính đúng đắn của thực nghiệm, cả 3 phương pháp dùng chung đúng 4 kiểm soát cứng trong `configs/protocol.yaml`:
  > 1. **Tiền xử lý đồng nhất:** `Resize(256) + CenterCrop(224)` và chuẩn hóa ImageNet; mặt nạ ground-truth nội suy `NEAREST` để giữ nguyên giá trị nhị phân.
  > 2. **Chia tập cố định (`seed=42`):** Tách `80% train` và `20% val` chỉ từ ảnh `train/good`. Code kiểm định schema tự động chặn mọi trường hợp tập `val` có `label != 0`.
  > 3. **Zero Test Leakage:** Tập test 584 ảnh chỉ dùng đúng 1 lần để báo cáo kết quả cuối; tuyệt đối không dùng test để chọn checkpoint, dò hyperparameter hay chỉnh ngưỡng.
  > 4. **Cấu hình công bằng cho One-Class SVM:** Vì `val` không có mẫu lỗi để grid-search, `gamma='scale'` chỉ tính trên phương sai tập train và `nu=0.05` được neo thẳng vào tỷ lệ đuôi 5% của ngưỡng `P95`."
- **Số liệu cần nhấn:** `5 categories`, `1,267` normal train/val (`1,013 train` + `254 val`), `584 test` (`181 good` + `403 defect`), `80/20 seed=42`, `P95`.
- **Chuyển Part 2:** *"Trên cùng một giao thức sạch sẽ đó, phần tiếp theo sẽ trình bày cơ chế của 3 phương pháp và kết quả benchmark tổng thể."*

---

### PART 2 — Three Unsupervised Paradigms & Core Benchmark *(3:00 – 6:00 | ~3 phút)*

#### Slide 4 — Three Unsupervised Paradigms & Evaluation Metrics *(3:00 – 4:10 | ~1 phút 10s)*
- **Mục tiêu:** Chứng minh hiểu sâu cơ chế Computer Vision và điểm yếu bản chất của từng paradigm, plus lý do dùng **Pixel PRO**.
- **Lời dẫn gợi ý:**
  > "Cả 3 mô hình đều cài đặt chung giao diện `BaseAnomalyMethod`, nhận cùng tensor `[3, 224, 224]` và xuất điểm bất thường mức ảnh (càng cao càng lỗi):
  > 1. **Convolutional Autoencoder (`autoencoder`):** Mạng CNN đối xứng 4 tầng nén xuống `[128, 14, 14]`, dùng **bilinear upsampling + Conv 3×3** thay cho transposed conv để tránh nhiễu ô bàn cờ, tối ưu hàm mất mát `MSE + 0.5·L1` trong 40 epoch và lấy trung bình **top 2% pixel** sai số cao nhất làm điểm mức ảnh. Điểm yếu cố hữu là *capacity dilemma*: nén mạnh thì làm mờ texture nền như vải dệt, nén yếu thì lại tái tạo luôn cả vết lỗi.
  > 2. **Multi-Scale One-Class SVM (`one_class`):** Dùng backbone đóng băng `WideResNet50-2` trích `layer2+3+4`, gộp cả `GAP + GMP` ra vector `7,168` chiều, chuẩn hóa `StandardScaler`, giảm chiều bằng `PCA` giữ 95% phương sai rồi fit `OneClassSVM` nhân RBF. Điểm yếu là phép global pooling xóa sạch tọa độ không gian — không xuất được bản đồ nhiệt và dễ bỏ sót lỗi nhỏ khi vật thể xoay.
  > 3. **PatchCore (`patchcore` & `patchcore_refined`):** Giữ lại lưới đặc trưng cục bộ trung cấp `layer2+3` (`28×28`, gom lân cận `3×3`), chiếu ngẫu nhiên trực giao xuống `384` chiều (`512` ở bản refined), nén 130k–200k patch bằng **k-Center Greedy coreset** xuống tối đa `10,000` patch (`15,000` ở bản refined) rồi chấm điểm k-NN có trọng số mật độ (Eq. 6).
  >
  > Về đánh giá định vị, ngoài `Pixel AUROC` (dễ bị thổi phồng bởi vùng nền chiếm 95% ảnh), nhóm dùng **Pixel PRO** — tính trọng số ngang nhau cho từng vùng lỗi liên thông trên đoạn `FPR ∈ [0, 0.3]` nên phản ánh trung thực khả năng bắt các vết xước nhỏ."
- **Số liệu/thuật ngữ cần nhấn:** `MSE + 0.5·L1`, `top-2%`, `7,168d → PCA 95%`, `layer2+3` `28×28`, `k-Center Greedy`, `Pixel PRO ∈ [0, 0.3]`.
- **Chuyển slide:** "Kết quả chạy thực tế trên toàn bộ 5 categories thể hiện như thế nào?"

#### Slide 5 — Overall Cross-Paradigm Benchmark & Deployment Footprint *(4:10 – 5:05 | ~55s)*
- **Mục tiêu:** Đọc gọn bảng tổng hợp trên cả 2 trục: **độ chính xác** và **chi phí triển khai** (`ms/img`, `MB/cat`, `Fit time`).
- **Lời dẫn gợi ý:**
  > "Đây là bảng kết quả trung bình trên 5 categories tại ngưỡng chuẩn `Val P95`. Có thể thấy **PatchCore dẫn đầu tuyệt đối**: `Image AUROC = 0.9702`, `F1 = 0.8692`, `Pixel AUROC = 0.9820` và `Pixel PRO = 0.9291` — vượt Autoencoder gần `+0.29` AUROC và `+31.6%` Pixel PRO, đồng thời giảm tỷ lệ báo động giả `FPR` từ `32.95%` xuống còn `10.57%`.
  >
  > Tuy nhiên nếu xét trên đường biên **Accuracy – Latency – Storage**:
  > - **Autoencoder** suy luận nhanh nhất (`47.41 ms/ảnh`) và nhẹ nhất (`3.40 MB/category`), nhưng tốn thời gian train lâu nhất (`2,410.6 giây`) và độ chính xác kém.
  > - **One-Class SVM** fit cực nhanh chỉ **`51.30 giây`** cho cả 5 categories (`0.8046` AUROC), nhưng không định vị được pixel.
  > - Bản tinh chỉnh **`patchcore_refined`** (tăng coreset 20% lên 15k patch, 512 chiều, `k=5`) hạ `FPR` trung bình xuống thấp nhất **`8.96%`** và nhích `PRO` lên **`0.9298`**, nhưng phải trả giá bằng dung lượng gấp đôi (`29.92 MB/cat` so với `15.66 MB/cat`) và thời gian fit gần gấp đôi (`566.1 giây`)."
- **Số liệu cần nhấn:** `0.9702 / 0.8692 / 0.9820 / 0.9291`, `56.99 ms/img`, `15.66 MB/cat`, `51.30 s` (OC-SVM fit), `8.96% FPR` (`patchcore_refined`).
- **Chuyển slide:** "Nhưng nếu chỉ nhìn con số trung bình sẽ bỏ lỡ bản chất tại sao từng mô hình sập ở những nhóm sản phẩm cụ thể."

#### Slide 6 — Per-Category Breakdown & Qualitative Localization *(5:05 – 6:00 | ~55s)*
- **Mục tiêu:** Giải thích sự sập đối lập giữa `carpet` (AE) và `screw` (OC-SVM) kèm bằng chứng trực quan `gallery_screw.png`.
- **Lời dẫn gợi ý:**
  > "Khi tách riêng từng category ở Bảng 2, giả thuyết **H1** được kiểm chứng rất sắc nét:
  > - Trên **`carpet`**, bề mặt sợi dệt tần số cao khiến **Autoencoder sập xuống `0.4438` Image AUROC và `0.320` PRO** — vì mạng không thể tái tạo chính xác từng sợi vải bình thường.
  > - Ngược lại, **One-Class SVM** đạt điểm gần tuyệt đối trên bề mặt đứng yên (`leather` `1.0000`, `bottle` `0.9623`), nhưng lại **sập xuống `0.4036` trên `screw`** — vì chiếc ốc xoay 360 độ khiến phép gộp toàn cục làm mờ mất vết xước nhỏ ở đầu và ren ốc.
  > - Trong khi đó, **PatchCore giữ trên `0.93` Image AUROC và trên `0.90` PRO ở cả 5 nhóm** (`bottle` đạt `1.0000`). Quan sát ảnh gallery của `screw` bên trái: Autoencoder phát sáng nhiễu dọc theo toàn bộ ren bình thường của ốc, còn PatchCore khoanh chuẩn xác đúng vết sứt đầu ốc và vết xước nhỏ. Ngoài ra, `patchcore_refined` nâng F1 của `screw` từ `0.6667` lên `0.7128`, nhưng lại làm giảm Recall P95 trên `transistor` (`0.700 → 0.525`)."
- **Số liệu cần nhấn:** AE `carpet = 0.4438` (`0.320 PRO`), OC-SVM `screw = 0.4036`, PatchCore `≥ 0.9324` & `> 0.90 PRO` trên cả 5 nhóm, Refined `screw F1: 0.6667 → 0.7128`.
- **Chuyển Part 3:** *"Câu hỏi tiếp theo trong RQ2 là: ngay cả khi PatchCore thắng lớn, liệu giao thức tiền xử lý `256→224` và cách chọn ngưỡng `P95` hiện tại có ẩn chứa rủi ro nào không?"*

---

### PART 3 — Methodological Audits: Crop & Threshold Validity *(6:00 – 9:00 | ~3 phút)*

#### Slide 7 — Audit 1: Preprocessing Center-Crop Audit *(6:00 – 7:25 | ~1 phút 25s)*
- **Mục tiêu:** Trình bày kiểm định hình học trên toàn bộ 403 mặt nạ lỗi để đánh giá tính hợp lệ của `Resize(256)+CenterCrop(224)`.
- **Lời dẫn gợi ý:**
  > "Hầu hết các bài trên MVTec AD đều dùng mặc định `Resize(256) + CenterCrop(224)` mà ít khi kiểm tra xem bước crop có cắt mất vết lỗi ở mép ảnh hay không. Nhóm đã viết script `audit_preprocessing_crop.py` để đo diện tích toàn bộ **403 mặt nạ ground-truth** trước và sau khi center-crop.
  >
  > Kết quả cho thấy hai mặt rõ ràng:
  > - **Tin tốt:** Có **`0 / 403`** mặt nạ bị xóa mất hoàn toàn — tức là nhãn mức ảnh `defect` được bảo toàn 100%, không biến ảnh lỗi thành ảnh sạch giả.
  > - **Rủi ro cục bộ:** Có **`43 / 403` ảnh (`10.67%`)** bị chạm biên crop và mất một phần vùng lỗi (trung bình mất **`15.79%`** diện tích trên nhóm bị ảnh hưởng). Điều đáng chú ý là hiện tượng này tập trung rất nặng vào đúng hai nhóm khó: **`22.50%` ảnh lỗi của `transistor`** (đặc biệt là **`60.0%`** lỗi `misplaced` và **`30.0%`** lỗi `bent_lead`), cùng **`45.83%`** lỗi `manipulated_front` của **`screw`** (toàn bộ 11 ca bị cắt của `screw` đều nằm ở loại lỗi này, mất tối đa tới `53.70%` diện tích). Điều này giải thích một phần vì sao việc giữ Recall cao trên `transistor` và `screw` lại khó hơn các nhóm khác."
- **Số liệu cần nhấn:** `0 / 403` erased, `43 / 403 (10.67%)` border-affected, `transistor 22.50%` (`misplaced 60%`), `screw/manipulated_front 45.83%`.
- **Chuyển slide:** "Sau tiền xử lý là bài toán chọn ngưỡng quyết định: liệu ngưỡng mặc định `P95` trên tập validation nhỏ có thực sự đáng tin cậy?"

#### Slide 8 — Audit 2: Bootstrap Threshold Stability (B = 1,000) & P90 vs. P95 *(7:25 – 9:00 | ~1 phút 35s)*
- **Mục tiêu:** Chứng minh rủi ro phương sai của `P95` trên tập `val` nhỏ (`42–64` ảnh) và sự đánh đổi `P90 vs P95` gắn với chi phí nhà máy.
- **Lời dẫn gợi ý:**
  > "Một điểm yếu ít được nhắc tới của các hệ thống anomaly detection là tập validation normal thường rất nhỏ — ở đây chỉ có **`42` đến `64` ảnh** mỗi category. Khi tính phân vị `P95`, ngưỡng thực chất chỉ phụ thuộc vào **2 đến 3 mẫu có điểm cao nhất** trong tập val.
  >
  > Nhóm đã chạy **bootstrap `B = 1,000` lần** trên tập validation của từng category và thấy một con số đáng giật mình: với PatchCore tại `P95`, độ lệch chuẩn của Recall lên tới **`20.19%` trên `screw`** (khoảng tin cậy 95% trải rộng từ `16.8%` đến `80.7%`) và **`20.10%` trên `transistor`** (`[40%, 100%]`).
  >
  > Khi hạ điểm vận hành từ `P95` xuống **`P90`**:
  > - Mean Recall của PatchCore tăng vọt **`+11.77%`** (`82.96% → 94.73%`), riêng `screw` tăng từ `50.4% → 78.2%` và `transistor` lên `100%`, đẩy **Mean F1 từ `0.8692` lên `0.9332`**.
  > - Đổi lại, chi phí phải trả rất minh bạch: **Mean FPR tăng `+7.67%`** (`10.57% → 18.24%`).
  > - Khi gắn vào hàm chi phí nhà máy (`C_FN / C_FP`), nếu chi phí bỏ lọt lỗi ngang bằng chi phí báo động giả (`1×`), `P90` cho tổng chi phí thấp nhất (`0.0904`); còn khi bỏ lọt sản phẩm lỗi đắt gấp `5×–10×`, dải `P80–P90` vượt trội hoàn toàn so với `P95`."
- **Số liệu cần nhấn:** `B = 1,000`, `n_val = 42–64`, `σ_Recall = 20.19%` (`screw`) & `20.10%` (`transistor`), `P95 → P90`: Recall `+11.77%` (`82.96% → 94.73%`), F1 `0.8692 → 0.9332`, FPR `+7.67%`.
- **Chuyển Part 4:** *"Nếu kiểm định 1 và 2 giải quyết tính đúng đắn của dữ liệu và ngưỡng, thì kiểm định thứ 3 đi thẳng vào câu hỏi khoa học ở RQ3: điều gì quyết định sức mạnh few-shot của PatchCore?"*

---

### PART 4 — Few-Shot Reference Diversity & Reproducibility *(9:00 – 12:00 | ~3 phút)*

#### Slide 9 — Audit 3: Few-Shot Reference Diversity vs. Raw Patch Count *(9:00 – 10:40 | ~1 phút 40s)*
- **Mục tiêu:** Phá vỡ lập luận ngây thơ "10 ảnh = 7,840 patch là đủ", dùng chỉ số hình học coreset (`L2 dispersion`, `5-NN radius`) để chứng minh cơ chế thật của **RQ3 / H3**.
- **Lời dẫn gợi ý:**
  > "Ở mức trung bình 5 categories, khi giảm dữ liệu huấn luyện normal xuống chỉ còn **`N = 10` ảnh**, PatchCore vẫn đạt **`0.8793` Image AUROC** và **`0.8862` Pixel PRO** — cao hơn cả Autoencoder (`0.6823`) lẫn One-Class SVM (`0.8046`) khi train trên toàn bộ dữ liệu.
  >
  > Tuy nhiên, nếu dừng ở trung bình sẽ rút ra kết luận sai. Dù mọi category đều nhận đúng một ngân sách thô là **`10 × 28 × 28 = 7,840` patch**, mức suy giảm khi tách từng category lại phân hóa cực mạnh:
  > - Với các bề mặt cố định hoặc đồng nhất như **`bottle`** và **`leather`**, AUROC hầu như không đổi — chỉ giảm **`0.0016`** và **`0.0020`** (`PRO` giữ trên `0.924`).
  > - Trái lại, **`screw` sập tới `-0.3691` AUROC** (từ `0.9324` rơi xuống `0.5632`, gần mức đoán ngẫu nhiên, và `PRO` giảm `-0.1728`).
  >
  > Để lý giải định lượng, nhóm đo độ phân tán hình học trên coreset đầy đủ (`analyze_fewshot_diversity.py`): `screw` và `transistor` có **độ phân tán $L_2$ lớn nhất (`10.85` và `10.31`)** cùng **bán kính phủ 5-NN thưa nhất (`6.97` và `7.54`)**. Vì các patch trong cùng một ảnh có tương quan không gian chứ không độc lập, 10 ảnh ốc vít chỉ phủ được một phần nhỏ các góc xoay `360°`, khiến những góc xoay normal chưa gặp ở tập test bị đẩy thành outlier. Kết luận cho H3: **độ đa dạng tham chiếu và độ phủ đa tạp normal mới quyết định khả năng few-shot, không phải số lượng patch thô.**"
- **Số liệu cần nhấn:** `N = 10` (`7,840` patches), mean `0.8793` AUROC / `0.8862` PRO, `bottle -0.0016`, `leather -0.0020`, `screw -0.3691` (`0.9324 → 0.5632`), `L2 dispersion 10.85`, `5-NN radius 6.97 / 7.54`.
- **Chuyển slide:** "Toàn bộ các thực nghiệm và 3 kiểm định vừa rồi đều được đóng gói thành một codebase có tính tái lập cao."

#### Slide 10 — Reproducibility & Software Architecture *(10:40 – 12:00 | ~1 phút 20s)*
- **Mục tiêu:** Chứng minh độ hoàn thiện kỹ thuật phần mềm (`configs/`, `src/`, `pytest`, `colab_runner.ipynb`, `deploy_hf_space.py`) để ăn trọn 15% điểm Reproducibility.
- **Lời dẫn gợi ý:**
  > "Về mặt kỹ thuật phần mềm và tính tái lập:
  > - Toàn bộ pipeline được tách lớp rõ ràng theo hướng **config-driven**: mọi siêu tham số, đường dẫn, seed đều nằm trong `configs/*.yaml` (`protocol.yaml` dùng chung và `configs/experiments/` cho các nghiên cứu mở rộng), còn logic dùng lại nằm trong `src/`.
  > - Nhóm xây dựng bộ kiểm thử tự động gồm **19 test cases (`pytest`)**: trong đó **14 unit & smoke tests chạy trực tiếp trên CPU chỉ mất ~36 giây** với dưới 200 MB RAM mà không cần tải bộ MVTec AD đầy đủ (kiểm tra chia tập không trùng lặp, chặn leakage trong `predictions.csv`, trọng số vùng PRO, hàm kiểm định crop-loss, bootstrap CI và callback Gradio). 5 test dữ liệu còn lại tự kích hoạt khi có đủ dataset trên máy.
  > - Toàn bộ quy trình từ tải dữ liệu, train cả 4 runs, xuất bảng/gallery cho đến chạy 3 kiểm định có thể tái lập **1-click trên Google Colab T4 GPU** qua `notebooks/colab_runner.ipynb`, kèm CLI suy luận từng ảnh (`predict_single.py`) và script đóng gói deploy lên Hugging Face Spaces (`deploy_hf_space.py`)."
- **Số liệu cần nhấn:** `19 pytest cases` (`14 CPU unit/smoke ~36s`), `configs/protocol.yaml`, `colab_runner.ipynb`, `predict_single.py`, `deploy_hf_space.py`, không chứa đường dẫn cá nhân cứng.
- **Chuyển Part 5:** *"Ngay sau đây là phần demo trực tiếp hệ thống Gradio 3 Tab và tổng kết các hạn chế của đề tài."*

---

### PART 5 — Live Gradio Demo, Limitations & Conclusion *(12:00 – 15:00 | ~3 phút)*

#### Slide 11 + Live Demo — 3-Tab Gradio QA Dashboard *(12:00 – 14:00 | ~2 phút)*
- **Mục tiêu:** Giới thiệu nhanh 15 giây trên Slide 11, sau đó chuyển ngay sang màn hình Gradio chạy live (~1 phút 45 giây) đúng 2 thao tác đắt giá nhất.
- **Lời dẫn mở Slide 11 (~15s):**
  > "Nhóm đã tích hợp toàn bộ checkpoint đã huấn luyện và ảnh mẫu thật MVTec AD vào ứng dụng **Gradio 3-Tab Industrial QA Dashboard** (`demo/app.py`): Tab 1 kiểm định từng sản phẩm, Tab 2 đối chiếu trực tiếp cả 3 phương pháp, và Tab 3 mô phỏng chi phí nhà máy. Em xin chuyển sang màn hình demo trực tiếp hai tính năng trọng tâm là Tab 2 và Tab 3."
- **Kịch bản thao tác Live Demo (~1 phút 45s):**
  1. **Bước 1 — Tab 2 (`3-Method Arena`):**
     - Click chọn 1 ảnh mẫu lỗi khó (`screw` hoặc `carpet` ở hàng Examples bên dưới) → bấm **"Chạy So Sánh Cả 3 Phương Pháp"**.
     - *Câu nói khi kết quả hiện ra:* *"Thầy có thể thấy trên cùng một ảnh lỗi `screw`/`carpet`, bảng đối chiếu trả về điểm số và ngưỡng Val P95 của cả 3 mô hình. Ở ảnh nhiệt bên dưới, Autoencoder bị nhiễu sáng khắp nền, One-Class SVM không có bản đồ định vị (hoặc đoán trượt trên `screw`), còn PatchCore khoanh chuẩn xác đúng vùng lỗi thực tế."*
  2. **Bước 2 — Tab 3 (`Benchmark & Cost Simulator`):**
     - Kéo nhanh xuống phần **Cost Simulator**, giữ `C_FP = $2` và kéo **`C_FN` từ `$2` (1×) lên `$20` (10×)** → bấm **"Tính Ngưỡng Tối Ưu Chi Phí"**.
     - *Câu nói khi biểu đồ cập nhật:* *"Khi chi phí lọt lỗi gấp 10 lần chi phí kiểm tra lại, hệ thống tự động khuyến nghị hạ ngưỡng từ `P90/P95` xuống `P80` để nâng Recall lên `95.8%` và tối thiểu hóa chi phí kỳ vọng trên mỗi sản phẩm."*
- **Phương án dự phòng (nếu demo gặp sự cố mạng/CPU chậm):** Không loay hoay debug trên bục; chuyển ngay sang Slide 6 (`gallery_screw.png`), Slide 14 (`false_alarm_cost_patchcore.png`) và Backup Slide 15 để giải thích trực tiếp bằng ảnh đã xuất.

#### Slide 12 — Limitations, Future Work & Conclusion *(14:00 – 15:00 | ~1 phút)*
- **Mục tiêu:** Thừa nhận trung thực 5 hạn chế kỹ thuật, gắn trực tiếp với 4 hướng khắc phục khả thi và chốt kết luận.
- **Lời dẫn gợi ý:**
  > "Cuối cùng, nhóm nhìn nhận thẳng **5 hạn chế** của nghiên cứu hiện tại:
  > 1. Thí nghiệm few-shot chạy với **1 seed cố định (`seed=42`)**, chưa đo phương sai chọn tập con tại `N=10`.
  > 2. Chuẩn **`256→224` center-crop làm mất mép 10.67%** số mặt nạ lỗi, tập trung ở `transistor` và `screw/manipulated_front`.
  > 3. Tập validation nhỏ (`42–64` ảnh) khiến ngưỡng đuôi **`P95` có phương sai Recall ~20%**.
  > 4. Chỉ số đa dạng `L2 dispersion` và `5-NN radius` hiện đo gián tiếp trên **coreset đầy đủ** thay vì từng tập con `N`.
  > 5. Đặc trưng CNN chuẩn **chưa bất biến xoay**, dẫn tới sập hiệu năng khi `screw` ít mẫu.
  >
  > Tương ứng, **4 hướng phát triển tiếp theo** rất cụ thể: (1) dùng padding bảo toàn tỷ lệ hoặc sliding-window để không cắt mép lỗi; (2) đánh giá đa seed kèm chọn mẫu normal tối đa hóa độ đa dạng (k-center cấp độ ảnh) và rotation augmentation có kiểm soát; (3) thay phân vị thực nghiệm thô bằng mô hình đuôi EVT hoặc conformal calibration; và (4) mở rộng sang reverse distillation / WinCLIP trên tập đa vật thể VisA.
  >
  > Tóm lại, dưới giao thức không rò rỉ dữ liệu test, **PatchCore đạt `0.9702` Image AUROC và `0.9291` PRO**, đồng thời 3 kiểm định đã chứng minh rằng **hình học crop, hiệu chuẩn ngưỡng theo chi phí và độ đa dạng tư thế tham chiếu** mới là yếu tố quyết định độ tin cậy khi triển khai thực tế. Nhóm em xin cảm ơn thầy và sẵn sàng trả lời câu hỏi ạ!"

---

## 3. Hướng dẫn dùng Backup Slides (Slides 13–15) trong Q&A

Bấm **`G`** (hoặc click nút **`Backup (13–15)`** trên thanh công cụ) để nhảy thẳng tới slide dữ liệu hỗ trợ câu trả lời:

- **Slide 13 (`patchcore_defect_breakdown.csv`):** Mở khi thầy hỏi *"Tại sao PatchCore có Image AUROC trên `screw` là `0.9324` và `transistor` là `0.9638` mà Recall ở P95 chỉ đạt `50.4%` và `70.0%`?"* → Chỉ thẳng vào `screw/thread_side` (`3/23 = 13.0%`), `screw/scratch_head` (`45.8%`) và `transistor/cut_lead` (`4/10 = 40.0%`), giải thích do ngưỡng `P95` bảo thủ kết hợp với cắt mép và góc xoay.
- **Slide 14 (`sample_sensitivity_curve.png` + `false_alarm_cost_patchcore.png`):** Mở khi thầy hỏi chi tiết đường cong nhạy mẫu ở các mốc `10, 25, 50, 100, Full` hoặc bảng số đầy đủ từ `P80` đến `P99` (`Cost 1× / 5× / 10×`).
- **Slide 15 (`gallery_carpet.png` & `gallery_transistor.png`):** Mở khi thầy muốn xem bằng chứng định vị pixel của các nhóm ngoài `screw` (cho thấy AE nhiễu nặng trên `carpet` với `PRO = 0.320` vs `0.909`, và PatchCore bắt chuẩn chân linh kiện trên `transistor` với `PRO = 0.937`).

---

## 4. Bộ 9 Câu hỏi Q&A Phản biện thường gặp & Cách trả lời ngắn gọn

1. **Q: Làm sao nhóm chắc chắn không có test leakage khi chọn hyperparameter cho cả 3 mô hình (nhất là One-Class SVM khi `val` không có ảnh lỗi)?**
   > **A:** Tập `val` được tách 20% hoàn toàn từ `train/good` (`seed=42`) và có kiểm tra schema tự động bắt buộc `val.label == 0`. Với Autoencoder, checkpoint tốt nhất chọn theo `val_loss` tái tạo ảnh normal. Với `One-Class SVM`, nhóm không grid-search `(nu, gamma)` trên tập test; `gamma='scale'` chỉ dùng phương sai tập train và `nu=0.05` được neo thẳng vào tỷ lệ đuôi 5% của quy tắc ngưỡng `P95`. Toàn bộ ngưỡng nhị phân đều lấy từ phân vị trên `val`.

2. **Q: Tại sao nhóm phải tính thêm `Pixel PRO` khi đã có `Pixel AUROC`?**
   > **A:** Trên MVTec AD, vùng lỗi thường chỉ chiếm vài phần trăm diện tích ảnh. `Pixel AUROC` tính trên từng pixel độc lập nên dễ bị vùng nền áp đảo (một vết nứt lớn được khoanh đúng sẽ che lấp việc bỏ sót nhiều vết xước nhỏ). Ngược lại, **PRO (Per-Region Overlap)** tách từng thành phần liên thông của ground-truth và cho trọng số ngang nhau rồi tích phân trên `FPR ∈ [0, 0.3]`. Nhờ vậy mới thấy rõ khoảng cách thật: ở `carpet`, AE đạt `0.586` Pixel AUROC nhưng PRO tụt xuống chỉ còn `0.320`, trong khi PatchCore giữ `0.909`.

3. **Q: Giải thích ngắn gọn tại sao Autoencoder sập trên `carpet` (`0.4438`) còn One-Class SVM sập trên `screw` (`0.4036`)?**
   > **A:** Hai hiện tượng phản ánh đúng bản chất kiến trúc:
   > - **Autoencoder** dùng bottleneck 128 chiều phải tự tái tạo lại từng pixel; bề mặt vải dệt `carpet` có kết cấu ngẫu nhiên tần số cao khiến sai số tái tạo trên ảnh bình thường cũng cao ngang ảnh lỗi.
   > - **One-Class SVM** dùng `GAP + GMP` toàn ảnh trên `WideResNet50-2`; khi chiếc ốc `screw` xoay 360 độ và vết xước chỉ chiếm vài chục pixel ở ren/đầu ốc, phép gộp toàn cục xóa mất vị trí không gian và hòa loãng tín hiệu lỗi vào nền.

4. **Q: Tại sao bản `patchcore_refined` tăng coreset lên 15,000 patch và chiều 512 nhưng `Image AUROC` trung bình lại nhích xuống nhẹ (`0.9702 → 0.9674`)?**
   > **A:** Thực tế `patchcore_refined` cải thiện đúng mục tiêu thiết kế trên chi tiết nhỏ: tăng `screw` F1 từ `0.6667` lên `0.7128`, tăng `screw` PRO lên `0.9227`, và giảm Mean FPR toàn cục từ `10.57%` xuống `8.96%`. Tuy nhiên, vì giảm `k` lân cận từ `9` xuống `5` và giữ nhiều patch hơn, điểm ngưỡng `P95` trên `transistor` nhạy hơn với các điểm ngoại lai nhẹ trong tập val, làm Recall `transistor` tại `P95` giảm (`0.700 → 0.525`) dù `Pixel PRO` của `transistor` vẫn tăng (`0.9366 → 0.9371`). Đây là lý do nhóm không chọn bừa cấu hình lớn hơn mà trình bày trung thực cả sự đánh đổi dung lượng gấp đôi (`29.92 MB/cat`).

5. **Q: `screw` của PatchCore có Image AUROC tận `0.9324`, tại sao Recall ở `P95` lại chỉ có `50.42%`?**
   > **A:** *(Mở Slide 8 & Backup Slide 13)* Có 2 nguyên nhân đo được trực tiếp: (1) `P95` trên `n_val = 64` ảnh bình thường chỉ dựa vào top 3 ảnh normal cao nhất, tạo phương sai bootstrap Recall cực lớn (`σ = 20.19%`); (2) loại lỗi `thread_side` rất mảnh chỉ đạt `13.0%` Recall ở `P95`. Khi hạ nhẹ ngưỡng xuống `P90`, Recall `screw` tăng vọt từ `50.4%` lên `78.2%` (`F1 = 0.8651`) mà FPR chỉ tăng từ `2.4%` lên `7.3%`.

6. **Q: Ở `N=10` ảnh normal, có đúng là PatchCore mạnh vì 10 ảnh sinh ra tới 7,840 patch nên không bị thiếu dữ liệu?**
   > **A:** Đó là nhận định chưa đủ nếu chỉ nhìn con số trung bình (`0.8793` AUROC). **Audit 3 (Slide 9)** của nhóm đã bác bỏ cách hiểu đơn giản này: cả 5 categories đều có đúng `7,840` patch tại `N=10`, nhưng `bottle`/`leather` gần như không giảm (`-0.0016` / `-0.0020`) còn `screw` sập `-0.3691`. Nguyên nhân là các patch trong cùng một bức ảnh có tương quan không gian mạnh; khi vật thể xoay 360° (`L2 dispersion = 10.85`), 10 ảnh không phủ hết các góc nhìn normal mới là nút thắt cổ chai.

7. **Q: `Resize(256)+CenterCrop(224)` cắt mất `10.67%` số mặt nạ lỗi, vậy kết quả so sánh có còn công bằng không?**
   > **A:** Kết quả vẫn công bằng giữa các mô hình vì cả 3 phương pháp dùng **chính xác cùng 1 pipeline tiền xử lý**, và kiểm định trên 403 mặt nạ xác nhận **`0 / 403` trường hợp bị xóa trắng nhãn lỗi**. Việc phát hiện `22.50%` mặt nạ `transistor` và `45.83%` lỗi `manipulated_front` của `screw` bị cắt mép chính là một đóng góp tự kiểm định giúp giải thích hạn chế recall ở biên và đề xuất thay bằng padding/sliding-window.

8. **Q: Nếu triển khai thực tế vào dây chuyền nhà máy từ kết quả này, nhóm đề xuất cấu hình nào?**
   > **A:** Chọn **PatchCore baseline (`15.66 MB/cat`, `~57 ms/img`)** thay vì `patchcore_refined` nếu cần gọn nhẹ và Recall cao, nhưng **không dùng cứng ngưỡng `P95`**. Thay vào đó, chọn ngưỡng theo tỷ lệ chi phí `C_FN / C_FP` (như Tab 3 của Demo): với dây chuyền phạt nặng hàng lỗi lọt ra thị trường (`5×–10×`), vận hành ở **`P85–P90`** giúp giữ Recall ~`95%` với F1 tối ưu (`0.9332` tại `P90`); riêng với vật thể xoay như `screw`, cần bổ sung ảnh tham chiếu đa góc hoặc rotation augmentation.

9. **Q: Thầy muốn kiểm tra code chống leakage hoặc chạy lại test nhanh ngay tại chỗ thì mở file nào?**
   > **A:**
   > - Giao thức & transform: [`configs/protocol.yaml`](../../configs/protocol.yaml) và [`src/data/mvtec.py`](../../src/data/mvtec.py)
   > - Chọn ngưỡng chỉ trên `val` & tính `PRO`: [`src/evaluation/threshold.py`](../../src/evaluation/threshold.py) và [`src/evaluation/metrics.py`](../../src/evaluation/metrics.py)
   > - Coreset & k-NN Eq. 6 của PatchCore: [`src/methods/patchcore/coreset.py`](../../src/methods/patchcore/coreset.py) và [`src/methods/patchcore/pipeline.py`](../../src/methods/patchcore/pipeline.py)
   > - Chạy kiểm thử nhanh trên CPU (~36s, không cần tải dataset): `python -m pytest -v`
