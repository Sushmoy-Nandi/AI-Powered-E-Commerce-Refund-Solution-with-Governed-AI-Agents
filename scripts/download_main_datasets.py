"""Helper script to download or import the full Kaggle Olist Brazilian E-Commerce dataset into data/raw/."""

import argparse
import shutil
import zipfile
from pathlib import Path

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

OLIST_FILES = [
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_products_dataset.csv",
    "olist_customers_dataset.csv",
    "product_category_name_translation.csv",
]


def import_from_zip(zip_path: Path) -> None:
    print(f"[1/2] Extracting Kaggle archive from: {zip_path} -> {RAW_DIR}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DIR)
    # Remove old generated return_abuse_file so DataIngestion bridges onto the real Olist order_ids
    abuse_file = RAW_DIR / "ecommerce_return_abuse_dataset.csv"
    if abuse_file.exists():
        abuse_file.unlink()
    print("[2/2] Extraction complete! Ready to run `python -m returnguard.pipeline.training_pipeline`.")


def download_via_kagglehub() -> None:
    try:
        import kagglehub  # type: ignore
    except ImportError:
        print("Installing `kagglehub` to download public Kaggle dataset without API keys...")
        import subprocess
        import sys

        subprocess.check_call([sys.executable, "-m", "pip", "install", "kagglehub"])
        import kagglehub  # type: ignore

    print("[1/2] Downloading `olistbr/brazilian-ecommerce` from Kaggle...")
    downloaded_dir = Path(kagglehub.dataset_download("olistbr/brazilian-ecommerce"))
    print(f"Downloaded to cache: {downloaded_dir}")

    copied = 0
    for fname in OLIST_FILES:
        src = downloaded_dir / fname
        if src.exists():
            shutil.copy2(src, RAW_DIR / fname)
            copied += 1
            print(f"  Copied {fname} -> {RAW_DIR / fname}")

    # Remove old generated return_abuse_file so DataIngestion aligns with the real 100k Olist order_ids
    abuse_file = RAW_DIR / "ecommerce_return_abuse_dataset.csv"
    if abuse_file.exists():
        abuse_file.unlink()

    print(f"[2/2] Successfully imported {copied} Olist tables into {RAW_DIR}!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download or import the main Olist Kaggle dataset")
    parser.add_argument(
        "--zip",
        type=str,
        default="",
        help="Optional path to a manually downloaded Kaggle `archive.zip` file",
    )
    args = parser.parse_args()

    if args.zip:
        import_from_zip(Path(args.zip))
    else:
        download_via_kagglehub()
