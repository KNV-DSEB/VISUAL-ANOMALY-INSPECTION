# Visual Anomaly Inspection (MVTec AD — Topic 2)

Course project for **Computer Vision**: **Automated visual quality inspection with few defect samples** on the [MVTec Anomaly Detection (MVTec AD)](https://www.mvtec.com/company/research/datasets/mvtec-ad) benchmark.

We implement, validate, and compare three anomaly detection approaches trained **exclusively on normal (`good`) images** under a strictly shared evaluation protocol:
1. **Convolutional Autoencoder Reconstruction (`autoencoder`)** — image-level scoring + pixel-level reconstruction error maps.
2. **PatchCore-style Feature Memory (`patchcore`)** — multi-scale local patch embeddings (`layer2 + layer3`), k-Center Greedy coreset subsampling, density-reweighted k-NN scoring, and pixel-level localization maps.
3. **One-Class Classification (`one_class`)** — multi-scale global CNN representations (`StandardScaler + PCA + One-Class SVM`).

---

## Headline Benchmark Results (5 MVTec AD Categories: `bottle`, `carpet`, `leather`, `screw`, `transistor`)

| Run / Method | Image AUROC $\uparrow$ | F1 (Val P95) $\uparrow$ | Precision $\uparrow$ | Recall $\uparrow$ | FPR $\downarrow$ | Pixel AUROC $\uparrow$ | Pixel PRO $\uparrow$ | Latency (ms/img) $\downarrow$ | Artifact (MB/cat) $\downarrow$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Autoencoder (`autoencoder`)** | 0.6823 | 0.5212 | 0.8097 | 0.4734 | 0.3295 | 0.7916 | 0.6133 | **47.41** | **3.40** |
| **One-Class SVM (`one_class`)** | 0.8046 | 0.7149 | 0.8022 | 0.7007 | 0.1972 | — | — | 52.74 | 9.48 |
| **PatchCore (`patchcore`)** | **0.9702** | **0.8692** | 0.9441 | **0.8296** | 0.1057 | **0.9820** | 0.9291 | 56.99 | 15.66 |
| **PatchCore Refined (`patchcore_refined`)** | 0.9674 | 0.8519 | **0.9462** | 0.7974 | **0.0896** | 0.9819 | **0.9298** | 59.89 | 29.92 |

*(Full per-category tables, defect-type breakdowns, sample-count sensitivity curves, false-alarm cost analyses, and methodological audit outputs are stored in [`results/metrics/`](results/metrics/main_comparison_table.csv) and [`results/figures/`](results/figures/sample_sensitivity_curve.png)).*

### Key Methodological Audit Findings

- **Preprocessing Center-Crop Audit ([`results/metrics/preprocessing_crop_audit.csv`](results/metrics/preprocessing_crop_audit.csv)):** `0/403` defect masks are completely erased under `Resize(256) + CenterCrop(224)`, while `43/403` (`10.67%`) experience partial border truncation (concentrated in `transistor` `22.50%` and `screw/manipulated_front` `45.83%`).
- **Bootstrap Threshold Stability (`B=1,000`, [`results/metrics/p90_vs_p95_comparison.csv`](results/metrics/p90_vs_p95_comparison.csv)):** Small normal validation sets (`42–64` images) cause high `P95` recall variance on `screw` ($\sigma = 20.19\%$) and `transistor` ($\sigma = 20.10\%$); shifting `PatchCore` from `P95` to `P90` raises mean Recall from `82.96%` to `94.73%` (Mean F1 `0.8692` $\rightarrow$ `0.9332`) alongside an FPR increase from `10.57%` to `18.24%`.
- **Few-Shot Reference Diversity ([`results/metrics/fewshot_diversity_analysis.csv`](results/metrics/fewshot_diversity_analysis.csv)):** At `N=10` normal images (`7,840` patches for every category), `PatchCore` maintains `0.8793` mean Image AUROC / `0.8862` PRO, with near-zero drop on aligned/stationary categories (`bottle`: `-0.0016`, `leather`: `-0.0020`) but a `-0.3691` AUROC collapse on rotated `screw` (`0.9324` $\rightarrow$ `0.5632`), demonstrating that normal-reference diversity and coreset coverage—not raw patch count—govern few-shot generalization.

---

## 1. Repository Architecture

```text
VISUAL-ANOMALY-INSPECTION/
├── configs/
│   ├── protocol.yaml                  # Shared dataset categories, preprocessing, split & P95 threshold rule
│   ├── autoencoder.yaml               # Autoencoder architecture, loss & top-k scoring config
│   ├── patchcore.yaml                 # PatchCore backbone, patch pooling & coreset config
│   ├── one_class.yaml                 # One-Class SVM feature extraction, PCA & RBF config
│   └── experiments/
│       ├── few_shot.yaml              # Normal-sample sensitivity & false-alarm cost config (I-01)
│       └── patchcore_refined.yaml     # Refined PatchCore configuration (I-02)
├── src/
│   ├── data/mvtec.py                  # Shared manifest builder, MVTecDataset & train subsampling
│   ├── methods/                       # BaseAnomalyMethod + autoencoder, patchcore, one_class modules
│   ├── evaluation/                    # Schema validation, val-only thresholds, AUROC/F1/PRO & error analysis
│   └── utils/                         # Seed, YAML/JSON I/O, backbones & heatmap/gallery visualization
├── scripts/
│   ├── download_mvtec.py              # Download selected MVTec AD categories from Hugging Face
│   ├── eda_mvtec.py                   # Category/defect count summary & sample grid
│   ├── train_and_predict.py           # Train & export standardized prediction bundles
│   ├── evaluate.py                    # Compute comparison tables, localization tables & error cases
│   ├── generate_galleries.py          # Generate 4-column localization galleries (Input|GT|AE|PatchCore)
│   ├── run_sensitivity.py             # Run sample-count sensitivity & false-alarm cost study
│   ├── audit_preprocessing_crop.py    # Audit 256->224 center-crop truncation across GT masks
│   ├── audit_threshold_stability.py   # Bootstrap P90/P95 threshold stability & CI comparison
│   ├── analyze_fewshot_diversity.py   # Analyze few-shot drop vs. memory-bank geometric diversity
│   ├── deploy_hf_space.py             # Stage & upload Gradio demo + checkpoints to HF Spaces
│   └── predict_single.py              # Single-image inspection CLI entry point
├── demo/
│   ├── app.py                         # 3-Tab Gradio Industrial QA Dashboard
│   └── sample_images/                 # Bundled MVTec AD sample images for instant demo inspection
├── notebooks/
│   └── colab_runner.ipynb             # 1-click Google Colab GPU execution notebook
├── docs/                              # Protocol note, Proposal, Milestone & IEEE report (final_report/ieee_latex/main.tex)
├── results/                           # Lightweight CSV metric tables & figures (committed to git)
└── tests/                             # Fast, low-RAM unit & smoke tests (pytest)
```

---

## 2. Local Setup & Verification

```powershell
python -m venv .venv
.\.venv\Scripts\activate               # Windows PowerShell
pip install -r requirements.txt

# Run the full unit & smoke test suite (runs in ~35s on CPU, <200 MB RAM, no dataset required)
python -m pytest -v
```

---

## 3. Running Full Experiments (Local GPU or Google Colab)

### Option A: Running on Google Colab (Recommended for Low-RAM / No-GPU Machines)
Open [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) in Google Colab (Runtime $\rightarrow$ Change runtime type $\rightarrow$ **T4 GPU**) and click **Run all**.

### Option B: Running via CLI Commands
```bash
# 1. Download MVTec AD (bottle, carpet, leather, screw, transistor) & run EDA
python scripts/download_mvtec.py
python scripts/eda_mvtec.py

# 2. Train and generate predictions for all 3 baseline methods
python scripts/train_and_predict.py --method all --artifacts-dir artifacts

# 3. Run refined PatchCore configuration (I-02)
python scripts/train_and_predict.py \
    --method patchcore \
    --config configs/experiments/patchcore_refined.yaml \
    --run-name patchcore_refined \
    --artifacts-dir artifacts

# 4. Compute unified comparison tables, Pixel AUROC / PRO, and error analysis (E-02, E-03, L-01)
python scripts/evaluate.py --artifacts-dir artifacts --results-dir results

# 5. Generate qualitative localization galleries (L-02)
python scripts/generate_galleries.py --artifacts-dir artifacts --results-dir results

# 6. Run normal-sample sensitivity & false-alarm cost trade-off analysis (I-01)
python scripts/run_sensitivity.py --artifacts-dir artifacts --results-dir results

# 7. Run methodological audits (crop truncation, bootstrap threshold stability, few-shot diversity)
python scripts/audit_preprocessing_crop.py --results-dir results --download-masks-only
python scripts/audit_threshold_stability.py --artifacts-dir artifacts --results-dir results
python scripts/analyze_fewshot_diversity.py --artifacts-dir artifacts --results-dir results
```

---

## 4. Single-Image Inference CLI & Interactive Gradio Demo (DM-01)

### Single-Image CLI
```bash
python scripts/predict_single.py \
    --image path/to/image.png \
    --category bottle \
    --method patchcore \
    --output-dir results/single_inspection
```

### Launching the 3-Tab Gradio Web UI Locally
```bash
python demo/app.py
```
Then open `http://127.0.0.1:7860` in your browser.

### Deploying to Hugging Face Spaces (So the Instructor Can Open Directly via Link)
1. Create a new **Space** on [Hugging Face Spaces](https://huggingface.co/spaces) and select **Gradio** as the Space SDK.
2. Run `python scripts/deploy_hf_space.py --dry-run` to preview the staged Space bundle (`demo/app.py`, `demo/sample_images/`, `results/metrics/`, and trained checkpoints), then deploy with `python scripts/deploy_hf_space.py --repo-id <owner>/<space-name>`.
3. Or push manually with `app_file: demo/app.py` in the Space `README.md` YAML header (built-in sample images and metrics load automatically).
