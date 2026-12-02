# Final Report (IEEE Conference Format) & 15-Minute Presentation Guide (F-02, F-03)

Tài liệu này tổng hợp **số liệu thực nghiệm chính thức** từ [`results/metrics/`](../../results/metrics/main_comparison_table.csv) và [`results/figures/`](../../results/figures/sample_sensitivity_curve.png), đồng bộ hoàn toàn với bản báo cáo IEEE LaTeX chính thức tại [`docs/final_report/ieee_latex/main.tex`](ieee_latex/main.tex) và khung thuyết trình 15 phút (5 phần, tiếng Anh).

---

## Phần 1: Các Bảng Số Liệu Chính Thức Dùng Cho Báo Cáo & Slide

### 1. Bảng so sánh tổng thể (Main Comparison — E-02 & I-02)
*(Trung bình trên 5 categories: `bottle`, `carpet`, `leather`, `screw`, `transistor` tại ngưỡng chuẩn Validation `P95`)*

| Method | Image AUROC $\uparrow$ | F1 (P95) $\uparrow$ | Precision $\uparrow$ | Recall $\uparrow$ | FPR $\downarrow$ | Pixel AUROC $\uparrow$ | Pixel PRO $\uparrow$ | Latency (ms/img) $\downarrow$ | Artifact (MB/cat) $\downarrow$ | Fit Time (s) $\downarrow$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Autoencoder** | 0.6823 | 0.5212 | 0.8097 | 0.4734 | 0.3295 | 0.7916 | 0.6133 | **47.41** | **3.40** | 2410.60 |
| **One-Class SVM** | 0.8046 | 0.7149 | 0.8022 | 0.7007 | 0.1972 | — | — | 52.74 | 9.48 | **51.30** |
| **PatchCore (Baseline)** | **0.9702** | **0.8692** | 0.9441 | **0.8296** | 0.1057 | **0.9820** | 0.9291 | 56.99 | 15.66 | 310.53 |
| **PatchCore (Refined — I-02)** | 0.9674 | 0.8519 | **0.9462** | 0.7974 | **0.0896** | 0.9819 | **0.9298** | 59.89 | 29.92 | 566.11 |

### 2. Bảng độ nhạy theo số lượng mẫu huấn luyện Normal (Sample-Count Sensitivity — I-01)
*(Nguồn: [`results/metrics/sample_sensitivity.csv`](../../results/metrics/sample_sensitivity.csv) & [`results/figures/sample_sensitivity_curve.png`](../../results/figures/sample_sensitivity_curve.png))*

| Số mẫu Normal / Category ($N$) | AE Image AUROC | AE Pixel PRO | OC-SVM Image AUROC | PatchCore Image AUROC | PatchCore Pixel AUROC | PatchCore Pixel PRO |
|---|---:|---:|---:|---:|---:|---:|
| **$N = 10$ mẫu** | 0.6126 | 0.4609 | 0.8115 | **0.8793** | **0.9662** | **0.8862** |
| **$N = 25$ mẫu** | 0.6401 | 0.5122 | 0.7954 | **0.9045** | **0.9764** | **0.9072** |
| **$N = 50$ mẫu** | 0.6516 | 0.5259 | 0.8009 | **0.9229** | **0.9776** | **0.9155** |
| **$N = 100$ mẫu** | 0.6879 | 0.5630 | 0.8061 | **0.9434** | **0.9815** | **0.9274** |
| **Full ($\approx 167\text{–}256$ mẫu)** | 0.6770 | 0.6059 | 0.8046 | **0.9702** | **0.9820** | **0.9291** |

> [!TIP]
> **Insight quan trọng về Few-Shot Diversity (RQ3 — đã cập nhật khớp `main.tex`):**
> Ở mức trung bình, với $N=10$ ảnh normal ($10 \times 28 \times 28 = 7.840$ patch/category), `PatchCore` vẫn đạt `Image AUROC = 0.8793` và `Pixel PRO = 0.8862` — vượt `Autoencoder` và `One-Class SVM` chạy trên toàn bộ dữ liệu. Tuy nhiên, phân rã theo category cho thấy **số lượng patch thô không quyết định hoàn toàn hiệu năng few-shot**: do các patch trong cùng một ảnh có tương quan không gian, nhóm bề mặt ít biến thiên tư thế (`bottle`: `-0.0016`, `leather`: `-0.0020`, `carpet`: `-0.0221`) gần như không suy giảm ở $N=10$, trong khi vật thể xoay $360^\circ$ (`screw`) sụp đổ `-0.3691` AUROC (`0.9324` $\rightarrow$ `0.5632`) vì 10 ảnh tham chiếu không phủ hết các góc xoay trên đa tạp normal.

### 3. Bảng phân tích chi phí Báo động giả vs. Bỏ lọt lỗi trên PatchCore (Post-Hoc Sensitivity — I-01)
*(Nguồn: [`results/metrics/false_alarm_cost.csv`](../../results/metrics/false_alarm_cost.csv) — Trung bình trên 5 categories; $\pi_{\text{test}} \approx 69\%$ vs. $\pi \in \{1\%, 5\%\}$)*

| Validation Percentile | FPR $\downarrow$ | Defect Recall (TPR) $\uparrow$ | Mean F1 $\uparrow$ | Test $\pi=69\%$ ($r=1$) $\downarrow$ | Test $\pi=69\%$ ($r=5$) $\downarrow$ | Test $\pi=69\%$ ($r=10$) $\downarrow$ | Factory $\pi=5\%$ ($r=10$) $\downarrow$ | Factory $\pi=1\%$ ($r=10$) $\downarrow$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **P80.0** | 29.35% | **95.80%** | 0.9152 | 0.1155 | **0.2410** | **0.3979** | 0.2998 | 0.2948 |
| **P85.0** | 24.58% | 95.40% | 0.9229 | 0.1044 | 0.2417 | 0.4134 | 0.2565 | 0.2479 |
| **P90.0 (Tối ưu F1)** | 18.24% | 94.73% | **0.9332** | **0.0904** | 0.2478 | 0.4445 | 0.1996 | 0.1858 |
| **P92.5** | 13.65% | 90.88% | 0.9191 | 0.0998 | 0.3441 | 0.6496 | **0.1752** | 0.1442 |
| **P95.0 (Baseline)** | 10.57% | 82.96% | 0.8692 | 0.1372 | 0.5624 | 1.0939 | 0.1856 | 0.1217 |
| **P97.5** | 6.74% | 73.19% | 0.7914 | 0.1844 | 0.8459 | 1.6728 | 0.1981 | 0.0935 |
| **P99.0** | 2.54% | 69.06% | 0.7516 | 0.1998 | 0.9636 | 1.9184 | 0.1788 | 0.0561 |
| **P99.5** | **1.92%** | 67.95% | 0.7428 | 0.2048 | 0.9949 | 1.9825 | 0.1785 | **0.0510** |

### 4. Tổng hợp 3 Kiểm định Chuyên sâu (Methodological Audits — `main.tex`)

#### Audit 1: Kiểm định cắt mép Ground-Truth Mask dưới `Resize(256) + CenterCrop(224)`
*(Nguồn: [`results/metrics/preprocessing_crop_audit.csv`](../../results/metrics/preprocessing_crop_audit.csv) & [`results/figures/preprocessing_crop_audit.png`](../../results/figures/preprocessing_crop_audit.png))*

| Category | Defect Images | Border-Affected | % Affected | Completely Erased | Mean Area Loss (%) | Max Area Loss (%) |
|---|---:|---:|---:|---:|---:|---:|
| `bottle` | 63 | 4 | 6.35% | 0 | 0.59% | 14.32% |
| `carpet` | 89 | 11 | 12.36% | 0 | 2.60% | 65.22% |
| `leather` | 92 | 8 | 8.70% | 0 | 0.89% | 30.94% |
| `screw` | 119 | 11 | 9.24% | 0 | 2.07% | 53.70% |
| `transistor` | 40 | 9 | **22.50%** | 0 | 2.04% | 38.12% |
| **Overall** | **403** | **43** | **10.67%** | **0** | **1.69%** | **65.22%** |

#### Audit 2: Độ ổn định ngưỡng Validation (Bootstrap $B=1{,}000$) & Đánh đổi `P90` vs `P95`
*(Nguồn: [`results/metrics/p90_vs_p95_comparison.csv`](../../results/metrics/p90_vs_p95_comparison.csv) & [`results/figures/threshold_stability_p90_p95.png`](../../results/figures/threshold_stability_p90_p95.png))*

| Run / Scope | Recall (P90) | FPR (P90) | Recall (P95) | FPR (P95) | $\Delta$Rec (P90-95) | $\Delta$FPR (P90-95) | Rec Std (P95) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `autoencoder` (mean) | 0.507 | 0.343 | 0.473 | 0.330 | +0.034 | +0.013 | 0.034 |
| `one_class` (mean) | 0.722 | 0.288 | 0.701 | 0.197 | +0.021 | +0.091 | 0.031 |
| `patchcore_refined` (mean) | 0.845 | 0.170 | 0.797 | 0.090 | +0.048 | +0.080 | 0.073 |
| `patchcore` (mean) | **0.947** | 0.182 | 0.830 | 0.106 | +0.118 | +0.077 | 0.087 |
| *PatchCore: screw* ($n_{\text{val}}=64$) | 0.782 | 0.073 | 0.504 | 0.024 | +0.277 | +0.049 | **0.202** |
| *PatchCore: transistor* ($n_{\text{val}}=43$) | 1.000 | 0.083 | 0.700 | 0.067 | +0.300 | +0.017 | **0.201** |

#### Audit 3: Suy giảm Few-Shot ($N=10$ vs Full) & Độ đa dạng hình học Coreset
*(Nguồn: [`results/metrics/fewshot_diversity_analysis.csv`](../../results/metrics/fewshot_diversity_analysis.csv) & [`results/figures/fewshot_category_degradation.png`](../../results/figures/fewshot_category_degradation.png))*

| Category | AUROC ($N=10$) | AUROC (Full) | Drop (Full–10) | PRO ($N=10$) | Bank $L_2$ Dispersion | 5-NN Radius |
|---|---:|---:|---:|---:|---:|---:|
| `bottle` | 0.9984 | 1.0000 | 0.0016 | 0.9241 | 9.36 | 5.25 |
| `carpet` | 0.9354 | 0.9575 | 0.0221 | 0.9102 | 6.75 | 5.93 |
| `leather` | 0.9956 | 0.9976 | 0.0020 | 0.9643 | 6.38 | 5.53 |
| `screw` | 0.5632 | 0.9324 | **0.3691** | 0.7428 | **10.85** | 6.97 |
| `transistor` | 0.9038 | 0.9638 | 0.0600 | 0.8894 | 10.31 | **7.54** |

---

## Phần 2: Báo cáo cuối kỳ chuẩn Hội nghị IEEE (Final Report — F-02)

Báo cáo chính thức đã được biên soạn đầy đủ bằng LaTeX theo mẫu `IEEEtran` tại:
- Mã nguồn LaTeX: [`docs/final_report/ieee_latex/main.tex`](ieee_latex/main.tex) và [`references.bib`](ieee_latex/references.bib)
- Gói Overleaf: [`docs/final_report/ieee_report_overleaf.zip`](ieee_report_overleaf.zip)

Cấu trúc báo cáo gồm 7 mục: **Abstract**, **I. Introduction**, **II. Related Works**, **III. Methodology** (RQ1–RQ3 & H1–H3, Architectures `CAE`/`OC-SVM`/`PatchCore`/`PatchCore-R`, Bootstrap, Cost & Diversity Metrics), **IV. Experimental Setup** (Dataset splits, Preprocessing, Hardware/Software Colab T4 GPU + GitHub), **V. Results** (6 bảng số liệu gồm Cross-Paradigm Few-Shot Table V & Cost Sweep Table IV + 6 hình vẽ gồm `sample_sensitivity_curve.png` và `false_alarm_cost_patchcore.png`), **VI. Discussion & Limitations**, và **VII. Conclusion**.

---

## Phần 3: Kịch bản Thuyết trình 15 Phút — 5 Phần (English Slides, Tự chọn người nói — F-03)

| Time | Section | Slides | Core Content & Key Metrics to Highlight |
|---|---|---|---|
| **0:00 – 3:00** | **Part 1** | **Slides 1–3** | **Problem Formulation, Dataset & Zero-Leakage Protocol:** Industrial label scarcity & open-set defects; Research Questions **RQ1–RQ3**; 5 MVTec AD categories (`1,267` normal train/val, `584` test = `181` good + `403` defect); shared `256→224` preprocessing, deterministic 80/20 normal-only split (`seed=42`), validation-only `P95` rule & automated schema guard. |
| **3:00 – 6:00** | **Part 2** | **Slides 4–6** | **Three Unsupervised Paradigms & Core Benchmark Results (RQ1):** Mechanism comparison (`CAE` vs `OC-SVM` vs `PatchCore` & `PatchCore-R`); Main Comparison & Deployment Trade-off Table (`PatchCore`: `0.9702` Image AUROC, `0.9820` Pixel AUROC, `0.9291` PRO, `56.99 ms`, `15.66 MB`, Colab T4 GPU + protocol diff vs [4]); Per-Category failures (`carpet` CAE collapse `0.4438`, `screw` OC-SVM collapse `0.4036`) + `gallery_screw.png` & `PatchCore-R` trade-offs. |
| **6:00 – 9:00** | **Part 3** | **Slides 7–8** | **Methodological Audits — Preprocessing & Threshold Validity (RQ2):** **Audit 1** (`preprocessing_crop_audit.png`): `0/403` erased masks, `43/403` (`10.67%`) border-truncated (`transistor` `22.50%`, `screw/manipulated_front` `45.83%`). **Audit 2** (`threshold_stability_p90_p95.png`): $B=1{,}000$ bootstrap reveals `P95` recall $\sigma \approx 20\text{ pp}$ on `screw`/`transistor`; `P90` boosts mean Recall `+11.77 pp` (`82.96%→94.73%`, Mean F1 `0.8692→0.9332`) for `+7.67 pp` FPR + asymmetric factory cost curve (`C_FN/C_FP`). |
| **9:00 – 12:00** | **Part 4** | **Slides 9–10** | **Cross-Paradigm Few-Shot, Reference Diversity & Reproducibility (RQ3):** **Audit 3** (`fewshot_category_degradation.png`): cross-paradigm `N=10` (`PatchCore 0.8793` vs `OC-SVM 0.8115` vs `CAE 0.6126`); at $N=10$ (`7,840` raw → `784` coreset patches), `bottle` (`-0.0016`, `5-NN 5.25`) & `leather` (`-0.0020`) stay stable while rotated `screw` collapses (`-0.3691`, `L2 disp 10.85`, `5-NN 6.97`). **Reproducibility Stack:** YAML configs (`configs/*.yaml`), 1-click Colab T4 notebook, `pytest` test suite (19 collected: 14 CPU smoke/unit + 5 dataset-gated), GitHub + HF Space deploy script. |
| **12:00 – 15:00** | **Part 5** | **Live Demo + Slides 11–12** | **Live Gradio QA Demo (~2 min) + Limitations & Conclusion (~1 min):** Demonstrate **Tab 2 (3-Method Arena)** on a challenging defect & **Tab 3 (Cost Simulator)** slider (`C_FN/C_FP`). Summarize **4 honest limitation groups** (single-seed few-shot, observational diversity proxy & 784-patch cap, fixed val pool & no crop-vs-nocrop metric ablation, baseline capacity & rotation non-equivariance), **4 future directions**, and open Q&A (+ Backup Slides). |
