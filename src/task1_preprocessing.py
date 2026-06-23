import pandas as pd
import re
from pathlib import Path

# Create directories if they are missing
Path("data/processed").mkdir(parents=True, exist_ok=True)

print("Loading dataset...")
# Note: Adjusted path to match your nested folder structure
df = pd.read_csv(
    "data/raw/complaints.csv/complaints.csv",
    low_memory=False
)

# Define target product categories
PRODUCT_MAPPING = {
    "Credit card": "Credit Card",
    "Credit card or prepaid card": "Credit Card",
    "Consumer Loan": "Personal Loan",
    "Payday loan, title loan, or personal loan": "Personal Loan",
    "Payday loan, title loan, personal loan, or advance loan": "Personal Loan",
    "Checking or savings account": "Savings Account",
    "Bank account or service": "Savings Account",
    "Money transfers": "Money Transfer",
    "Money transfer, virtual currency, or money service": "Money Transfer"
}

# 1. Filter by target products
df = df[df["Product"].isin(PRODUCT_MAPPING.keys())].copy()

# 2. Remove missing narratives
df = df[df["Consumer complaint narrative"].notna()].copy()

# 3. Create the clean unified product category column
df["product_category"] = df["Product"].map(PRODUCT_MAPPING)

print("\nRows after filtering:")
print(df.shape)


def clean_text(text):
    # Convert to lowercase
    text = str(text).lower()

    # Define common boilerplate phrases to remove
    boilerplate_patterns = [
        r"i am writing to file a complaint",
        r"i am filing a complaint",
        r"this complaint is about",
        r"i would like to file a complaint",
        r"consumer complaint"
    ]

    for pattern in boilerplate_patterns:
        text = re.sub(pattern, "", text)

    # Remove special characters, keep letters and numbers
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Normalize multiple whitespaces into a single space
    text = re.sub(r"\s+", " ", text)

    return text.strip()


print("\nCleaning narratives...")
# Apply the cleaning pipeline to every complaint narrative
df["cleaned_narrative"] = df["Consumer complaint narrative"].apply(clean_text)

# Drop rows that became completely empty after clearing out boilerplate phrases
df = df[df["cleaned_narrative"].str.len() > 0].copy()

print("\nFinal Shape:")
print(df.shape)

# Save the final file to your processed data folder
output_file = "data/processed/filtered_complaints.csv"
df.to_csv(output_file, index=False)

print(f"\nSaved cleaned data to: {output_file}")
print("\nTASK 1 COMPLETE")