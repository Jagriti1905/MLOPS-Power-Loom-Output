"""Create the canonical cleaned training dataset."""

import pandas as pd
from pathlib import Path
from mp026.clean import clean


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FILE = BASE_DIR / "data" / "raw" / "train.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "train_cleaned.csv"


def clean_data() -> pd.DataFrame:
    """Clean the original training data once and save the result."""
    df = pd.read_csv(RAW_FILE)
    print("Original shape:", df.shape)

    cleaned = clean(df)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(OUTPUT_FILE, index=False)

    print("Cleaned shape:", cleaned.shape)
    print("Saved to:", OUTPUT_FILE)
    return cleaned


if __name__ == "__main__":
    clean_data()
