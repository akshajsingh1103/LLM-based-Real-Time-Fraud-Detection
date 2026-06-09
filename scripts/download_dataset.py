"""
Download the Credit Card Fraud Detection dataset from Kaggle.

Uses kagglehub for automated download, with graceful fallback instructions
if automation fails.

Usage:
    python scripts/download_dataset.py
"""

import shutil
import sys
from pathlib import Path

# Resolve project root (one level up from scripts/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = PROJECT_ROOT / "data" / "raw"
TARGET_FILE = TARGET_DIR / "creditcard.csv"


def download_with_kagglehub() -> Path:
    """Download dataset using kagglehub and return the path to creditcard.csv."""
    try:
        import kagglehub
    except ImportError:
        print("ERROR: kagglehub is not installed. Run: pip install kagglehub")
        sys.exit(1)

    print("Downloading dataset via kagglehub...")
    dataset_path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
    dataset_dir = Path(dataset_path)
    print(f"  kagglehub downloaded to: {dataset_dir}")

    # Search for creditcard.csv in the returned directory
    candidates = list(dataset_dir.rglob("creditcard.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"creditcard.csv not found in downloaded directory: {dataset_dir}"
        )

    return candidates[0]


def main():
    # Check if dataset already exists
    if TARGET_FILE.exists():
        size_mb = TARGET_FILE.stat().st_size / (1024 * 1024)
        print(f"Dataset already exists at: {TARGET_FILE} ({size_mb:.1f} MB)")
        print("To re-download, delete the file first.")
        return

    # Ensure target directory exists
    TARGET_DIR.mkdir(parents=True, exist_ok=True)

    try:
        source_csv = download_with_kagglehub()
        print(f"  Found CSV at: {source_csv}")

        # Copy to standardized location
        shutil.copy2(source_csv, TARGET_FILE)
        size_mb = TARGET_FILE.stat().st_size / (1024 * 1024)
        print(f"\nSUCCESS: Dataset copied to {TARGET_FILE} ({size_mb:.1f} MB)")

    except Exception as e:
        print(f"\nERROR: Automated download failed: {e}")
        print()
        print("=" * 60)
        print("MANUAL FALLBACK")
        print("=" * 60)
        print("1. Go to: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
        print("2. Download creditcard.csv")
        print(f"3. Place it at: {TARGET_FILE}")
        print("=" * 60)
        sys.exit(1)


if __name__ == "__main__":
    main()
