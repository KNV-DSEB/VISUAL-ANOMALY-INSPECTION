"""Stage and upload the Gradio demo + checkpoints directly to a Hugging Face Space (Option A)."""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO_ID = "ruoc188/mvtec-visual-anomaly-inspection"

SPACE_YAML_HEADER = """---
title: MVTec AD Visual Anomaly Inspection
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
python_version: '3.11'
app_file: demo/app.py
pinned: false
license: mit
---
"""

IGNORE_PATTERNS = shutil.ignore_patterns("__pycache__", "*.pyc", ".gitkeep", ".DS_Store")


def _build_space_readme() -> str:
    """Prepend the Hugging Face Space YAML configuration to the repository README."""
    repo_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8").lstrip()
    return f"{SPACE_YAML_HEADER}\n{repo_readme}"


def _build_space_requirements() -> str:
    """Filter out gradio (managed by sdk_version) and pytest from Space requirements."""
    raw_lines = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    kept: list[str] = []
    for line in raw_lines:
        stripped = line.strip()
        pkg = stripped.split("==")[0].split(">=")[0].split("<=")[0].strip().lower()
        if pkg in {"gradio", "pytest"}:
            continue
        kept.append(line)
    return "\n".join(kept).strip() + "\n"


def stage_space_bundle(stage_dir: Path, include_refined: bool = True) -> dict[str, tuple[int, float]]:
    """Copy code, sample images, metrics CSVs, and checkpoints into `stage_dir`."""
    # 1. Core library & configs
    shutil.copytree(REPO_ROOT / "src", stage_dir / "src", ignore=IGNORE_PATTERNS)
    shutil.copytree(REPO_ROOT / "configs", stage_dir / "configs", ignore=IGNORE_PATTERNS)

    # 2. Required inference scripts
    scripts_dst = stage_dir / "scripts"
    scripts_dst.mkdir(parents=True, exist_ok=True)
    for script_name in ("__init__.py", "predict_single.py", "train_and_predict.py"):
        src_file = REPO_ROOT / "scripts" / script_name
        if src_file.exists():
            shutil.copy2(src_file, scripts_dst / script_name)

    # 3. Gradio app & bundled real sample images
    demo_dst = stage_dir / "demo"
    demo_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "demo" / "app.py", demo_dst / "app.py")
    if (REPO_ROOT / "demo" / "sample_images").is_dir():
        shutil.copytree(
            REPO_ROOT / "demo" / "sample_images",
            demo_dst / "sample_images",
            ignore=IGNORE_PATTERNS,
        )

    # 4. Precomputed benchmark & cost-simulation CSVs
    metrics_src = REPO_ROOT / "results" / "metrics"
    if metrics_src.is_dir():
        metrics_dst = stage_dir / "results" / "metrics"
        metrics_dst.mkdir(parents=True, exist_ok=True)
        for csv_file in sorted(metrics_src.glob("*.csv")):
            shutil.copy2(csv_file, metrics_dst / csv_file.name)

    # 5. Trained checkpoints
    ckpt_groups = ["autoencoder", "one_class", "patchcore"]
    if include_refined:
        ckpt_groups.append("patchcore_refined")
    for group in ckpt_groups:
        src_ckpt = REPO_ROOT / "artifacts" / "checkpoints" / group
        if src_ckpt.is_dir():
            shutil.copytree(
                src_ckpt,
                stage_dir / "artifacts" / "checkpoints" / group,
                ignore=IGNORE_PATTERNS,
            )

    # 6. Space README.md & requirements.txt
    (stage_dir / "README.md").write_text(_build_space_readme(), encoding="utf-8")
    (stage_dir / "requirements.txt").write_text(_build_space_requirements(), encoding="utf-8")

    # Summarize staged contents by top-level directory
    summary: dict[str, tuple[int, float]] = {}
    for item in sorted(stage_dir.iterdir()):
        if item.is_file():
            summary[item.name] = (1, item.stat().st_size / (1024.0 * 1024.0))
        else:
            files = [p for p in item.rglob("*") if p.is_file()]
            mb = sum(p.stat().st_size for p in files) / (1024.0 * 1024.0)
            summary[f"{item.name}/"] = (len(files), mb)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Target HF Space repo id (owner/name).")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Stage bundle and print summary + generated Space files without uploading.",
    )
    parser.add_argument(
        "--skip-refined",
        action="store_true",
        help="Exclude artifacts/checkpoints/patchcore_refined to reduce upload size.",
    )
    parser.add_argument(
        "--commit-message",
        default="Deploy Gradio 6 Visual Anomaly Inspection UI and checkpoints",
        help="Commit message on the Hugging Face Space.",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="hf_space_stage_") as tmp:
        stage_dir = Path(tmp)
        summary = stage_space_bundle(stage_dir, include_refined=not args.skip_refined)

        total_files = sum(cnt for cnt, _ in summary.values())
        total_mb = sum(mb for _, mb in summary.values())
        print(f"Staged bundle for Space: {args.repo_id}")
        for name, (cnt, mb) in summary.items():
            print(f"  - {name:<20} {cnt:>4} files   {mb:>7.2f} MB")
        print(f"Total: {total_files} files, {total_mb:.2f} MB")

        if args.dry_run:
            print("\n--- Generated Space README.md header ---")
            print(SPACE_YAML_HEADER.strip())
            print("\n--- Generated Space requirements.txt ---")
            print((stage_dir / "requirements.txt").read_text(encoding="utf-8").strip())
            return 0

        api = HfApi()
        try:
            user = api.whoami()
            print(f"\nAuthenticated on Hugging Face as: {user.get('name', 'unknown')}")
        except Exception as exc:
            print(
                "\n[ERROR] Chua dang nhap Hugging Face CLI.\n"
                "Hay chay lenh sau tren PowerShell roi thu lai:\n"
                "  .\\.venv\\Scripts\\hf.exe auth login",
                file=sys.stderr,
            )
            print(f"Detail: {exc}", file=sys.stderr)
            return 1

        print(f"\nUploading {total_files} files ({total_mb:.2f} MB) to https://huggingface.co/spaces/{args.repo_id} ...")
        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=args.repo_id,
            repo_type="space",
            commit_message=args.commit_message,
        )
        print(f"Done! Space URL: https://huggingface.co/spaces/{args.repo_id}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
