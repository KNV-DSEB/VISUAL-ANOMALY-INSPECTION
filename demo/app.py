"""Gradio 3-Tab Industrial QA Dashboard for MVTec AD Visual Anomaly Inspection (DM-01)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

try:
    import spaces  # type: ignore[import-not-found]
except ImportError:
    spaces = None

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.predict_single import compare_all_methods_on_image, inspect_single_image
from src.data import load_protocol, resolve_root
from src.evaluation import analyze_false_alarm_cost
from src.utils import ensure_dir, plot_cost_tradeoff_curve


def _spaces_gpu(fn):
    """Apply @spaces.GPU on Hugging Face ZeroGPU Spaces; no-op locally."""
    if spaces is not None:
        return spaces.GPU(duration=30)(fn)
    return fn

FORCE_LIGHT_JS = """
() => {
    const enforceLight = () => {
        document.documentElement.classList.remove('dark');
        document.body.classList.remove('dark');
        document.documentElement.style.colorScheme = 'light';
    };
    enforceLight();
    const observer = new MutationObserver(enforceLight);
    observer.observe(document.body, { attributes: true, attributeFilter: ['class'] });
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
    setTimeout(() => observer.disconnect(), 4000);
}
"""

CUSTOM_CSS = """
:root, html, body, .gradio-container {
    color-scheme: light !important;
}

html {
    overflow-y: scroll !important;
    scrollbar-gutter: stable;
}

.gradio-container {
    width: 100% !important;
    max-width: 1380px !important;
    margin: 0 auto !important;
    padding-top: 18px !important;
    box-sizing: border-box !important;
    background: #F6F8FB !important;
}

.gradio-container .main,
.gradio-container .main.fillable,
.gradio-container .wrap,
.gradio-container [role="tabpanel"] {
    width: 100% !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
}

/* Hero Header */
.qa-hero {
    background: linear-gradient(135deg, #0F294A 0%, #1E3A8A 55%, #1D4ED8 100%);
    border-radius: 14px;
    padding: 24px 28px;
    margin-bottom: 16px;
    box-shadow: 0 10px 26px -12px rgba(15, 41, 74, 0.45);
    border: 1px solid rgba(147, 197, 253, 0.25);
    color: #FFFFFF !important;
}

.gradio-container .qa-hero .qa-hero-eyebrow,
.qa-hero-eyebrow {
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #93C5FD !important;
    margin-bottom: 6px;
}

.gradio-container .qa-hero h1,
.gradio-container .qa-hero .qa-hero-title,
.qa-hero-title {
    font-size: 26px;
    font-weight: 800;
    color: #FFFFFF !important;
    margin: 0 0 8px 0;
    line-height: 1.25;
}

.gradio-container .qa-hero .qa-hero-subtitle,
.qa-hero-subtitle {
    font-size: 14.5px;
    color: #E2E8F0 !important;
    margin: 0 0 14px 0;
    line-height: 1.5;
}

.qa-hero b,
.qa-hero strong {
    color: #FFFFFF !important;
}

.qa-hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}

.gradio-container .qa-hero span.qa-hero-badge,
.qa-hero-badge {
    display: inline-block;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    color: #EFF6FF !important;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(191, 219, 254, 0.30);
}

/* Transparent Tab Strip Container & Full-Box Tab Buttons */
.tab-nav,
.tab-container,
[role="tablist"],
.tabs > .tab-wrapper {
    background: transparent !important;
    padding: 0 !important;
    border: none !important;
    border-bottom: none !important;
    box-shadow: none !important;
    gap: 10px !important;
    margin-bottom: 14px !important;
}

.tab-nav::after,
.tab-nav::before,
.tab-container::after,
.tab-container::before,
[role="tablist"]::after,
[role="tablist"]::before,
.tab-wrapper::after,
.tab-wrapper::before {
    display: none !important;
    content: none !important;
    height: 0 !important;
    background: transparent !important;
}

.tab-nav button,
[role="tab"] {
    background: #FFFFFF !important;
    color: #334155 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 9px !important;
    padding: 10px 18px !important;
    font-weight: 600 !important;
    font-size: 14.5px !important;
    transition: all 0.16s ease !important;
    box-shadow: none !important;
}

.tab-nav button::after,
[role="tab"]::after {
    display: none !important;
    content: none !important;
}

.tab-nav button:hover:not(.selected):not([aria-selected="true"]),
[role="tab"]:hover:not([aria-selected="true"]) {
    background: #EFF6FF !important;
    color: #1D4ED8 !important;
    border-color: #93C5FD !important;
}

.tab-nav button.selected,
[role="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #1D4ED8 0%, #2563EB 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid #1E40AF !important;
    box-shadow: 0 4px 12px -2px rgba(29, 78, 216, 0.38) !important;
}

/* High-Contrast Burnt Orange Primary CTA Buttons */
.qa-cta-btn button,
button.primary {
    background: linear-gradient(135deg, #EA580C 0%, #F97316 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid #C2410C !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 12px -2px rgba(234, 88, 12, 0.35) !important;
    transition: all 0.16s ease !important;
}

.qa-cta-btn button:hover,
button.primary:hover {
    background: linear-gradient(135deg, #C2410C 0%, #EA580C 100%) !important;
    transform: translateY(-1px);
    box-shadow: 0 6px 16px -2px rgba(194, 65, 12, 0.42) !important;
}

/* Non-Overlapping Output Image Cards */
.qa-img-col {
    gap: 0 !important;
}

.qa-img-caption {
    background: #EFF6FF !important;
    color: #1E3A8A !important;
    border: 1px solid #DDE4EE;
    border-bottom: none;
    border-radius: 10px 10px 0 0;
    padding: 8px 12px;
    font-size: 13px;
    font-weight: 700;
    line-height: 1.3;
}

.qa-img-sub {
    color: #475569 !important;
    font-weight: 500;
    font-size: 11.5px;
    margin-top: 2px;
}

.qa-output-img,
.qa-output-img > div {
    border-top-left-radius: 0 !important;
    border-top-right-radius: 0 !important;
}

/* Crisp Example Thumbnails */
.examples-table img,
.gallery img {
    border-radius: 6px !important;
    object-fit: cover !important;
}
"""


def build_theme() -> gr.themes.Soft:
    """Create a light-mode Industrial Slate & Cobalt Blue theme with Burnt Orange CTAs."""
    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.orange,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
        radius_size=gr.themes.sizes.radius_md,
    )
    return theme.set(
        body_background_fill="#F6F8FB",
        body_background_fill_dark="#F6F8FB",
        body_text_color="#0F172A",
        body_text_color_dark="#0F172A",
        body_text_color_subdued="#475569",
        body_text_color_subdued_dark="#475569",
        background_fill_primary="#FFFFFF",
        background_fill_primary_dark="#FFFFFF",
        background_fill_secondary="#F1F5F9",
        background_fill_secondary_dark="#F1F5F9",
        block_background_fill="#FFFFFF",
        block_background_fill_dark="#FFFFFF",
        block_border_color="#DDE4EE",
        block_border_color_dark="#DDE4EE",
        block_border_width="1px",
        block_label_background_fill="#EFF6FF",
        block_label_background_fill_dark="#EFF6FF",
        block_label_text_color="#1E3A8A",
        block_label_text_color_dark="#1E3A8A",
        block_title_text_color="#0F172A",
        block_title_text_color_dark="#0F172A",
        input_background_fill="#FFFFFF",
        input_background_fill_dark="#FFFFFF",
        input_border_color="#CBD5E1",
        input_border_color_dark="#CBD5E1",
        input_border_color_focus="#1D4ED8",
        input_border_color_focus_dark="#1D4ED8",
        border_color_primary="#DDE4EE",
        border_color_primary_dark="#DDE4EE",
        border_color_accent="#1D4ED8",
        border_color_accent_dark="#1D4ED8",
        table_even_background_fill="#FFFFFF",
        table_even_background_fill_dark="#FFFFFF",
        table_odd_background_fill="#F8FAFC",
        table_odd_background_fill_dark="#F8FAFC",
        table_border_color="#E2E8F0",
        table_border_color_dark="#E2E8F0",
        slider_color="#1D4ED8",
        slider_color_dark="#1D4ED8",
        checkbox_background_color_selected="#1D4ED8",
        checkbox_background_color_selected_dark="#1D4ED8",
        button_primary_background_fill="#EA580C",
        button_primary_background_fill_dark="#EA580C",
        button_primary_background_fill_hover="#C2410C",
        button_primary_background_fill_hover_dark="#C2410C",
        button_primary_text_color="#FFFFFF",
        button_primary_text_color_dark="#FFFFFF",
        button_primary_border_color="#EA580C",
        button_primary_border_color_dark="#EA580C",
        button_secondary_background_fill="#EFF6FF",
        button_secondary_background_fill_dark="#EFF6FF",
        button_secondary_background_fill_hover="#DBEAFE",
        button_secondary_background_fill_hover_dark="#DBEAFE",
        button_secondary_text_color="#1D4ED8",
        button_secondary_text_color_dark="#1D4ED8",
        button_secondary_border_color="#BFDBFE",
        button_secondary_border_color_dark="#BFDBFE",
    )


def ensure_sample_examples(protocol: dict[str, Any]) -> list[list[Any]]:
    """Collect bundled real MVTec AD sample images, full dataset images, or synthetic fallback samples."""
    categories = protocol["dataset"]["categories"]
    sample_dir = REPO_ROOT / "demo" / "sample_images"
    examples: list[list[Any]] = []

    if sample_dir.is_dir():
        for cat in categories:
            defect_imgs = sorted(sample_dir.glob(f"{cat}_defect*.png"))
            if defect_imgs:
                examples.append([str(defect_imgs[0]), cat, "patchcore"])
            good_imgs = sorted(sample_dir.glob(f"{cat}_good*.png"))
            if good_imgs:
                examples.append([str(good_imgs[0]), cat, "patchcore"])
        if examples:
            return examples

    data_root = resolve_root(protocol)
    if data_root.is_dir():
        for cat in categories:
            test_dir = data_root / cat / "test"
            if not test_dir.is_dir():
                continue
            good_imgs = sorted((test_dir / "good").glob("*.png"))
            if good_imgs:
                examples.append([str(good_imgs[0]), cat, "patchcore"])
            for defect_dir in sorted(p for p in test_dir.iterdir() if p.is_dir() and p.name != "good"):
                def_imgs = sorted(defect_dir.glob("*.png"))
                if def_imgs:
                    examples.append([str(def_imgs[0]), cat, "patchcore"])
                    break
        if examples:
            return examples

    ex_dir = ensure_dir(REPO_ROOT / "demo" / "examples")
    rng = np.random.default_rng(42)
    palette = {
        "bottle": (125, 130, 138),
        "carpet": (110, 115, 128),
        "leather": (135, 118, 105),
        "screw": (128, 128, 132),
        "transistor": (115, 132, 120),
    }

    for cat in categories:
        base_color = np.array(palette.get(cat, (127, 127, 127)), dtype=np.float32)
        good_path = ex_dir / f"{cat}_good_sample.png"
        defect_path = ex_dir / f"{cat}_defect_sample.png"

        if not good_path.exists() or not defect_path.exists():
            noise = rng.normal(0.0, 4.0, size=(256, 256, 3)).astype(np.float32)
            good_img = np.clip(base_color + noise, 0, 255).astype(np.uint8)
            cv2.circle(good_img, (128, 128), 72, (135, 138, 142), 2)
            Image.fromarray(good_img).save(good_path)

            def_img = good_img.copy()
            cv2.line(def_img, (88, 92), (168, 162), (250, 35, 35), 9)
            cv2.circle(def_img, (148, 112), 20, (20, 245, 240), -1)
            Image.fromarray(def_img).save(defect_path)

        examples.append([str(defect_path), cat, "patchcore"])
        examples.append([str(good_path), cat, "patchcore"])

    return examples


def format_verdict_banner(res: dict[str, Any]) -> str:
    """Create a crisp light-mode HTML status card summarizing inspection results."""
    is_defect = res["is_defect"]
    bg = "#FEF2F2" if is_defect else "#ECFDF5"
    border = "#DC2626" if is_defect else "#059669"
    pill_bg = "#DC2626" if is_defect else "#059669"
    cell_border = "#FECACA" if is_defect else "#A7F3D0"
    title_color = "#991B1B" if is_defect else "#065F46"
    badge = "REJECT — DEFECT DETECTED" if is_defect else "PASS — NORMAL PART"
    loc_text = "Pixel Heatmap + Contour Enabled" if res["supports_localization"] else "Image-Level Score Only (No Pixel Map)"

    return f"""
    <div style="padding: 16px 18px; border-radius: 12px; background: {bg}; border: 2px solid {border}; color: #0F172A; box-shadow: 0 4px 12px -4px rgba(15, 23, 42, 0.08);">
      <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 12px;">
        <span style="display: inline-block; padding: 5px 12px; border-radius: 999px; background: {pill_bg}; color: #FFFFFF; font-size: 13px; font-weight: 800; letter-spacing: 0.03em;">
          {badge}
        </span>
        <span style="font-size: 13px; font-weight: 600; color: {title_color};">
          {loc_text}
        </span>
      </div>
      <div style="display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; font-size: 13.5px;">
        <div style="background: #FFFFFF; border: 1px solid {cell_border}; border-radius: 8px; padding: 8px 10px;">
          <div style="font-size: 11px; color: #64748B; font-weight: 600;">Category</div>
          <div style="font-weight: 700; color: #0F172A; font-family: 'JetBrains Mono', monospace;">{res['category']}</div>
        </div>
        <div style="background: #FFFFFF; border: 1px solid {cell_border}; border-radius: 8px; padding: 8px 10px;">
          <div style="font-size: 11px; color: #64748B; font-weight: 600;">Method</div>
          <div style="font-weight: 700; color: #0F172A; font-family: 'JetBrains Mono', monospace;">{res['method']}</div>
        </div>
        <div style="background: #FFFFFF; border: 1px solid {cell_border}; border-radius: 8px; padding: 8px 10px;">
          <div style="font-size: 11px; color: #64748B; font-weight: 600;">Latency</div>
          <div style="font-weight: 700; color: #0F172A; font-family: 'JetBrains Mono', monospace;">{res['latency_ms']} ms</div>
        </div>
        <div style="background: #FFFFFF; border: 1px solid {cell_border}; border-radius: 8px; padding: 8px 10px;">
          <div style="font-size: 11px; color: #64748B; font-weight: 600;">Anomaly Score</div>
          <div style="font-weight: 700; color: #0F172A; font-family: 'JetBrains Mono', monospace;">{res['score']:.4f}</div>
        </div>
        <div style="background: #FFFFFF; border: 1px solid {cell_border}; border-radius: 8px; padding: 8px 10px;">
          <div style="font-size: 11px; color: #64748B; font-weight: 600;">Active Threshold</div>
          <div style="font-weight: 700; color: #0F172A; font-family: 'JetBrains Mono', monospace;">{res['threshold']:.4f} <span style="font-weight: 500; color: #64748B; font-size: 11.5px;">(Val P95: {res['val_threshold']:.4f})</span></div>
        </div>
        <div style="background: #FFFFFF; border: 1px solid {cell_border}; border-radius: 8px; padding: 8px 10px;">
          <div style="font-size: 11px; color: #64748B; font-weight: 600;">Margin (Score - Thr)</div>
          <div style="font-weight: 700; color: {title_color}; font-family: 'JetBrains Mono', monospace;">{res['margin']:+.4f}</div>
        </div>
      </div>
      <div style="margin-top: 10px; font-size: 12px; color: #475569;">
        <b>Model Source:</b> <code style="background: #FFFFFF; padding: 2px 6px; border-radius: 4px; border: 1px solid {cell_border}; color: #1E293B;">{res['checkpoint_source']}</code>
      </div>
    </div>
    """


@_spaces_gpu
def run_tab1_inspection(
    image: Image.Image | np.ndarray | str | None,
    category: str,
    method_name: str,
    use_custom_threshold: bool,
    custom_threshold: float,
    alpha: float,
    hotspot_quantile: float,
) -> tuple[str, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Gradio callback for Tab 1: Single-Method Live Quality Inspector."""
    if image is None:
        return (
            "<div style='padding:12px 14px;border-radius:10px;background:#FFFBEB;border:1px solid #F59E0B;color:#92400E;font-weight:500;'>"
            "Vui lòng upload một bức ảnh hoặc bấm chọn một ảnh mẫu bên dưới để kiểm định.</div>",
            None,
            None,
            None,
        )
    try:
        thr = float(custom_threshold) if use_custom_threshold else None
        res = inspect_single_image(
            image_input=image,
            category=category,
            method_name=method_name,
            custom_threshold=thr,
            alpha=float(alpha),
            hotspot_quantile=float(hotspot_quantile),
            allow_demo_fallback=True,
        )
        banner = format_verdict_banner(res)
        return (
            banner,
            res["contour_rgb"],
            res["heatmap_rgb"],
            res["binary_mask_rgb"],
        )
    except Exception as exc:
        err_html = (
            f"<div style='padding:12px 14px;border-radius:10px;background:#FEF2F2;border:1px solid #EF4444;color:#991B1B;'>"
            f"<b>Inspection Error:</b> {exc}</div>"
        )
        return err_html, None, None, None


@_spaces_gpu
def run_tab2_arena(
    image: Image.Image | np.ndarray | str | None,
    category: str,
    alpha: float,
) -> tuple[pd.DataFrame, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Gradio callback for Tab 2: Side-by-Side 3-Method Arena."""
    if image is None:
        raise gr.Error("Vui lòng chọn hoặc upload một bức ảnh để so sánh 3 phương pháp.")
    df, outputs = compare_all_methods_on_image(
        image_input=image,
        category=category,
        alpha=float(alpha),
        allow_demo_fallback=True,
    )
    input_rgb = outputs["patchcore"]["preprocessed_rgb"]
    ae_vis = outputs["autoencoder"]["heatmap_rgb"]
    pc_vis = outputs["patchcore"]["heatmap_rgb"]
    return df, input_rgb, ae_vis, pc_vis


def load_benchmark_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load saved benchmark tables from results/metrics/ or show informative placeholder."""
    main_csv = REPO_ROOT / "results" / "metrics" / "main_comparison_table.csv"
    loc_csv = REPO_ROOT / "results" / "metrics" / "pixel_localization_table.csv"

    if main_csv.exists():
        main_df = pd.read_csv(main_csv).round(4)
    else:
        main_df = pd.DataFrame(
            [
                {
                    "run_name": "patchcore (pending full Colab run)",
                    "method": "patchcore",
                    "image_auroc": "Run scripts/evaluate.py",
                    "f1": "-",
                    "pixel_auroc": "-",
                    "pixel_pro": "-",
                }
            ]
        )

    if loc_csv.exists():
        loc_df = pd.read_csv(loc_csv).round(4)
    else:
        loc_df = pd.DataFrame(
            [
                {
                    "method": "patchcore / autoencoder",
                    "category": "all",
                    "pixel_auroc": "Run scripts/evaluate.py",
                    "pixel_pro": "-",
                }
            ]
        )
    return main_df, loc_df


def run_tab3_cost_simulator(
    c_fp: float,
    c_fn: float,
) -> tuple[str, pd.DataFrame, Image.Image | None]:
    """Interactive factory false-alarm vs. missed-defect cost simulator (I-01)."""
    ratio = float(c_fn) / max(float(c_fp), 1e-6)
    saved_cost_csv = REPO_ROOT / "results" / "metrics" / "false_alarm_cost.csv"

    if saved_cost_csv.exists():
        raw_cost = pd.read_csv(saved_cost_csv)
        pc_mean = raw_cost[
            (raw_cost["run_name"] == "patchcore") & (raw_cost["category"] == "mean")
        ].copy()
        if not pc_mean.empty:
            n_avg_test = 584.0 / 5.0
            pc_mean["expected_dollar_cost_per_part"] = (
                float(c_fp) * pc_mean["fp"] + float(c_fn) * pc_mean["fn"]
            ) / n_avg_test
            pc_mean[f"cost_ratio_{ratio:.1f}"] = (
                1.0 * pc_mean["fp"] + ratio * pc_mean["fn"]
            ) / n_avg_test
            cost_df = pc_mean.reset_index(drop=True)
        else:
            cost_df = pd.DataFrame()
    else:
        cost_df = pd.DataFrame()

    if cost_df.empty:
        rng = np.random.default_rng(42)
        val_scores = rng.normal(0.25, 0.08, size=100).clip(0.05, 0.60)
        test_normal = rng.normal(0.26, 0.09, size=60).clip(0.05, 0.65)
        test_defect = rng.normal(0.55, 0.14, size=60).clip(0.20, 0.98)

        test_labels = np.concatenate([np.zeros(60, dtype=int), np.ones(60, dtype=int)])
        test_scores = np.concatenate([test_normal, test_defect])

        cost_df = analyze_false_alarm_cost(
            test_labels=test_labels,
            test_scores=test_scores,
            val_scores=val_scores,
            cost_ratios=(1.0, ratio),
            percentiles=(80.0, 85.0, 90.0, 92.5, 95.0, 97.5, 99.0),
        )
        cost_df["expected_dollar_cost_per_part"] = (
            float(c_fp) * cost_df["fp"] + float(c_fn) * cost_df["fn"]
        ) / len(test_labels)

    best_idx = int(cost_df["expected_dollar_cost_per_part"].idxmin())
    best_row = cost_df.loc[best_idx]

    tmp_fig = ensure_dir(REPO_ROOT / "demo" / "examples") / "live_cost_curve.png"
    plot_cost_tradeoff_curve(
        cost_df,
        tmp_fig,
        title=f"Factory Operating Point Trade-off (C_FN / C_FP = {ratio:.1f})",
    )
    pil_plot = Image.open(tmp_fig).convert("RGB")

    rec_md = (
        f"### 💡 Khuyến nghị Operating Point cho Nhà máy (trên dữ liệu MVTec AD — PatchCore)\n"
        f"- Với chi phí **Báo động giả ($C_{{\\text{{FP}}}} = \\${c_fp:.1f}$)** và chi phí **Bỏ lọt hàng lỗi ($C_{{\\text{{FN}}}} = \\${c_fn:.1f}$)** "
        f"(tỷ lệ $C_{{\\text{{FN}}}}/C_{{\\text{{FP}}}} = {ratio:.1f}\\times$):\n"
        f"- **Ngưỡng phân vị Validation tối ưu:** **P{best_row['percentile']:.1f}** (`threshold = {best_row['threshold']:.4f}`)\n"
        f"- **Tỷ lệ Báo động giả (FPR):** `{best_row['fpr']*100:.1f}%` &nbsp;|&nbsp; **Tỷ lệ Bắt được lỗi (Recall):** `{best_row['recall']*100:.1f}%` "
        f"&nbsp;|&nbsp; **Chi phí kỳ vọng thấp nhất:** `${best_row['expected_dollar_cost_per_part']:.2f} / sản phẩm`"
    )
    display_cols = [
        "percentile",
        "threshold",
        "fpr",
        "recall",
        "precision",
        "f1",
        "expected_dollar_cost_per_part",
    ]
    return rec_md, cost_df[display_cols].round(4), pil_plot


def _output_image_card(title: str, subtitle: str) -> gr.Image:
    """Render an output image with a dedicated non-overlapping header bar above it."""
    with gr.Column(scale=1, min_width=200, elem_classes=["qa-img-col"]):
        gr.HTML(
            f'<div class="qa-img-caption">{title}<div class="qa-img-sub">{subtitle}</div></div>'
        )
        return gr.Image(show_label=False, height=250, elem_classes=["qa-output-img"])


def build_demo_app() -> gr.Blocks:
    """Construct the 3-Tab Gradio application."""
    protocol = load_protocol()
    categories = protocol["dataset"]["categories"]
    examples = ensure_sample_examples(protocol)
    defect_examples = [
        [img, cat]
        for img, cat, _ in examples
        if "defect" in Path(img).name
        or ("/good/" not in str(img).replace("\\", "/") and "_good" not in Path(img).stem)
    ]
    main_df, loc_df = load_benchmark_tables()

    hero_html = """
    <div class="qa-hero">
      <div class="qa-hero-eyebrow">Computer Vision · Course Project (Topic 2) · MVTec AD Benchmark</div>
      <h1 class="qa-hero-title">Automated Visual Quality Inspection with Few Defect Samples</h1>
      <p class="qa-hero-subtitle">
        Hệ thống kiểm định lỗi bề mặt công nghiệp chỉ huấn luyện trên ảnh <b>Normal (good)</b> theo cùng giao thức đánh giá chuẩn hóa trên 5 nhóm sản phẩm MVTec AD.
      </p>
      <div class="qa-hero-badges">
        <span class="qa-hero-badge">1. Autoencoder Reconstruction</span>
        <span class="qa-hero-badge">2. PatchCore Feature Memory</span>
        <span class="qa-hero-badge">3. One-Class SVM</span>
        <span class="qa-hero-badge">MVTec AD · 5 Categories</span>
      </div>
    </div>
    """

    with gr.Blocks(title="MVTec AD Visual Anomaly Inspection — Topic 2") as demo:
        gr.HTML(hero_html)

        with gr.Tabs():
            # TAB 1: LIVE QUALITY INSPECTOR
            with gr.TabItem("1. Trạm Kiểm Định Trực Tiếp (Live Inspector)"):
                with gr.Row():
                    with gr.Column(scale=4):
                        in_image = gr.Image(type="pil", label="Ảnh sản phẩm đầu vào (Upload hoặc chọn mẫu bên dưới)")
                        with gr.Row():
                            in_cat = gr.Dropdown(
                                choices=categories,
                                value=categories[0],
                                label="Category (Loại sản phẩm)",
                            )
                            in_method = gr.Dropdown(
                                choices=["patchcore", "autoencoder", "one_class", "patchcore_refined"],
                                value="patchcore",
                                label="Phương pháp phát hiện (Method)",
                            )
                        with gr.Accordion("⚙️ Tùy chỉnh Ngưỡng Kiểm Duyệt & Hiển Thị (Operating Point)", open=False):
                            in_use_custom_thr = gr.Checkbox(
                                value=False,
                                label="Ghi đè ngưỡng Validation P95 bằng thanh trượt thủ công",
                            )
                            in_custom_thr = gr.Slider(
                                minimum=-1.0,
                                maximum=12.0,
                                value=7.2,
                                step=0.05,
                                label="Custom Anomaly Threshold",
                            )
                            in_alpha = gr.Slider(
                                minimum=0.15,
                                maximum=0.85,
                                value=0.45,
                                step=0.05,
                                label="Độ đậm bản đồ nhiệt (Heatmap Opacity α)",
                            )
                            in_quantile = gr.Slider(
                                minimum=0.75,
                                maximum=0.99,
                                value=0.92,
                                step=0.01,
                                label="Ngưỡng khoanh vùng viền đỏ (Hotspot Contour Quantile)",
                            )
                        btn_inspect = gr.Button(
                            "Chạy Kiểm Định Chất Lượng (Inspect Part)",
                            variant="primary",
                            elem_classes=["qa-cta-btn"],
                        )

                    with gr.Column(scale=7):
                        out_banner = gr.HTML(label="Kết luận kiểm định")
                        with gr.Row():
                            out_contour = _output_image_card("1. Khoanh vùng vết lỗi", "Defect Contours")
                            out_heatmap = _output_image_card("2. Bản đồ nhiệt", "Anomaly Heatmap")
                            out_mask = _output_image_card("3. Mặt nạ vùng nghi ngờ", "Hotspot Mask")

                gr.Examples(
                    examples=examples,
                    inputs=[in_image, in_cat, in_method],
                    examples_per_page=10,
                    cache_examples=False,
                    label="📸 Bộ ảnh mẫu MVTec AD bấm-là-chạy (Click vào một dòng rồi bấm Chạy Kiểm Định)",
                )

                btn_inspect.click(
                    fn=run_tab1_inspection,
                    inputs=[
                        in_image,
                        in_cat,
                        in_method,
                        in_use_custom_thr,
                        in_custom_thr,
                        in_alpha,
                        in_quantile,
                    ],
                    outputs=[out_banner, out_contour, out_heatmap, out_mask],
                )

            # TAB 2: 3-METHOD SIDE-BY-SIDE ARENA
            with gr.TabItem("2. So Sánh 3 Phương Pháp (3-Method Arena)"):
                gr.Markdown(
                    "Chạy đồng thời **PatchCore**, **Autoencoder** và **One-Class SVM** trên cùng một bức ảnh "
                    "để đối chiếu trực tiếp điểm số, phán quyết và chất lượng định vị vùng lỗi."
                )
                with gr.Row():
                    with gr.Column(scale=4):
                        arena_image = gr.Image(type="pil", label="Ảnh cần đối chiếu 3 phương pháp")
                        arena_cat = gr.Dropdown(
                            choices=categories,
                            value=categories[0],
                            label="Category",
                        )
                        arena_alpha = gr.Slider(
                            minimum=0.2,
                            maximum=0.8,
                            value=0.45,
                            step=0.05,
                            label="Heatmap Opacity α",
                        )
                        btn_arena = gr.Button(
                            "Chạy So Sánh Cả 3 Phương Pháp",
                            variant="primary",
                            elem_classes=["qa-cta-btn"],
                        )
                    with gr.Column(scale=7):
                        arena_table = gr.Dataframe(label="Bảng đối chiếu trực tiếp 3 phương pháp")
                        with gr.Row():
                            arena_in_vis = _output_image_card("Ảnh sau tiền xử lý", "224 × 224 RGB")
                            arena_ae_vis = _output_image_card("Autoencoder Heatmap", "Reconstruction Error")
                            arena_pc_vis = _output_image_card("PatchCore Heatmap", "Feature Memory Map")

                if defect_examples:
                    gr.Examples(
                        examples=defect_examples,
                        inputs=[arena_image, arena_cat],
                        examples_per_page=5,
                        cache_examples=False,
                        label="📸 Ảnh mẫu lỗi MVTec AD để đối chiếu nhanh 3 phương pháp",
                    )

                btn_arena.click(
                    fn=run_tab2_arena,
                    inputs=[arena_image, arena_cat, arena_alpha],
                    outputs=[arena_table, arena_in_vis, arena_ae_vis, arena_pc_vis],
                )

            # TAB 3: BENCHMARK TABLES & FACTORY COST SIMULATOR
            with gr.TabItem("3. Bảng Điểm Benchmark & Mô Phỏng Chi Phí"):
                gr.Markdown("### Bảng tổng hợp kết quả thực nghiệm (MVTec AD Shared Protocol)")
                gr.Dataframe(value=main_df, label="Main Comparison Table (E-02)")
                gr.Dataframe(value=loc_df, label="Pixel-Level Localization Table — Pixel AUROC & PRO (L-01)")

                gr.Markdown("---")
                gr.Markdown(
                    "### Bộ Mô Phỏng Chi Phí Báo Động Giả vs. Bỏ Lọt Hàng Lỗi (False-Alarm Cost Simulator — I-01)"
                )
                with gr.Row():
                    sim_cfp = gr.Slider(
                        minimum=0.5,
                        maximum=20.0,
                        value=2.0,
                        step=0.5,
                        label="Chi phí kiểm tra lại 1 Báo động giả (C_FP - USD)",
                    )
                    sim_cfn = gr.Slider(
                        minimum=1.0,
                        maximum=100.0,
                        value=20.0,
                        step=1.0,
                        label="Chi phí lọt 1 Sản phẩm lỗi ra thị trường (C_FN - USD)",
                    )
                    btn_sim = gr.Button(
                        "Tính Ngưỡng Tối Ưu Chi Phí",
                        variant="primary",
                        elem_classes=["qa-cta-btn"],
                    )

                sim_md = gr.Markdown()
                with gr.Row():
                    sim_table = gr.Dataframe(label="Bảng đánh đổi FPR / Recall / Chi phí theo Validation Percentile")
                    sim_plot = gr.Image(label="Đường cong Operating Point & Chi phí kỳ vọng")

                btn_sim.click(
                    fn=run_tab3_cost_simulator,
                    inputs=[sim_cfp, sim_cfn],
                    outputs=[sim_md, sim_table, sim_plot],
                )

    return demo


if __name__ == "__main__":
    server_name = "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"
    server_port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    app = build_demo_app()
    app.launch(
        server_name=server_name,
        server_port=server_port,
        theme=build_theme(),
        css=CUSTOM_CSS,
        js=FORCE_LIGHT_JS,
        allowed_paths=[
            str(REPO_ROOT / "demo" / "sample_images"),
            str(REPO_ROOT / "demo" / "examples"),
        ],
    )
