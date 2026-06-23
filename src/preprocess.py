import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# -------------------------------------------------------------------------
# Create directories if missing
# -------------------------------------------------------------------------
Path("data/processed").mkdir(parents=True, exist_ok=True)
Path("plots").mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------------
# Load Dataset
# -------------------------------------------------------------------------
print("Loading dataset...")
df = pd.read_csv(
    "data/raw/complaints.csv/complaints.csv",
    low_memory=False
)
print("\nDataset Shape:")
print(df.shape)
print("\nColumns:")
print(df.columns.tolist())
print("\nFirst 5 Rows:")
print(df.head())
print("\nMissing Values:")
print(df.isnull().sum())

# -------------------------------------------------------------------------
# Find narrative column
# -------------------------------------------------------------------------
possible_columns = [
    "Consumer complaint narrative",
    "consumer_complaint_narrative"
]
narrative_col = None
for col in possible_columns:
    if col in df.columns:
        narrative_col = col
        break

if narrative_col is None:
    raise ValueError(
        "Consumer complaint narrative column not found."
    )
print(f"\nNarrative Column Found: {narrative_col}")

# -------------------------------------------------------------------------
# Product Distribution
# -------------------------------------------------------------------------
print("\nCalculating Product Distribution...")
product_counts = df["Product"].value_counts()
print(product_counts.head(20))

plt.figure(figsize=(12, 6))
product_counts.head(15).plot(kind="bar")
plt.title("Top 15 Complaint Products")
plt.xlabel("Product")
plt.ylabel("Complaint Count")
plt.tight_layout()
plt.savefig("plots/product_distribution.png")
plt.close()

# -------------------------------------------------------------------------
# Narrative Availability
# -------------------------------------------------------------------------
print("\nAnalyzing Narrative Availability...")
with_narrative = df[narrative_col].notna().sum()
without_narrative = df[narrative_col].isna().sum()
print(f"With Narrative: {with_narrative:,}")
print(f"Without Narrative: {without_narrative:,}")

narrative_stats = pd.DataFrame({
    "Category": ["With Narrative", "Without Narrative"],
    "Count": [with_narrative, without_narrative]
})

plt.figure(figsize=(6, 6))
sns.barplot(
    x="Category",
    y="Count",
    data=narrative_stats
)
plt.title("Narrative Availability")
plt.tight_layout()
plt.savefig("plots/narrative_availability.png")
plt.close()

# -------------------------------------------------------------------------
# Narrative Length Analysis (Sampled)
# -------------------------------------------------------------------------
print("\nCalculating Narrative Lengths...")

sample_df = (
    df[df[narrative_col].notna()]
    .sample(
        n=min(100000, df[narrative_col].notna().sum()),
        random_state=42
    )
)

sample_df["word_count"] = (
    sample_df[narrative_col]
    .astype(str)
    .str.split()
    .str.len()
)

print("\nWord Count Statistics:")
print(sample_df["word_count"].describe())

plt.figure(figsize=(10, 6))
sample_df["word_count"].hist(bins=50)
plt.title("Narrative Length Distribution")
plt.xlabel("Word Count")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("plots/narrative_length_distribution.png")
plt.close()

# -------------------------------------------------------------------------
# Filter & Count Length Thresholds
# -------------------------------------------------------------------------
very_short = (sample_df["word_count"] < 10).sum()
very_long = (sample_df["word_count"] > 1000).sum()

print(f"\nVery Short Narratives (<10 words): {very_short:,}")
print(f"Very Long Narratives (>1000 words): {very_long:,}")

print("\nEDA COMPLETE! Plots saved to the 'plots/' directory.")