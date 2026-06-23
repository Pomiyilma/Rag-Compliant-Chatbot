import pandas as pd
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Create directories if they are missing
Path("data/processed").mkdir(parents=True, exist_ok=True)

print("Loading cleaned dataset...")
df = pd.read_csv("data/processed/filtered_complaints.csv")
print("\nDataset Shape:")
print(df.shape)

# -------------------------------------------------------------------------
# Stratified Sampling
# -------------------------------------------------------------------------
SAMPLE_SIZE = 12000

# Sample from each product category proportionally
sample_df = (
    df.groupby("product_category", group_keys=False)
    .apply(
        lambda x: x.sample(
            int(SAMPLE_SIZE * len(x) / len(df)),
            random_state=42
        )
    )
)

print("\nSample Shape:")
print(sample_df.shape)

print("\nSample Distribution:")
print(sample_df["product_category"].value_counts())

sample_df.to_csv("data/processed/sample_complaints.csv", index=False)

# -------------------------------------------------------------------------
# Chunking
# -------------------------------------------------------------------------
print("\nCreating chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunk_records = []

# Loop over the sampled data and split text into manageable pieces
for _, row in sample_df.iterrows():
    complaint_text = row["cleaned_narrative"]
    chunks = splitter.split_text(str(complaint_text))
    
    for idx, chunk in enumerate(chunks):
        chunk_records.append({
            "complaint_id": row["Complaint ID"],
            "product_category": row["product_category"],
            "chunk_index": idx,
            "chunk_text": chunk
        })

chunk_df = pd.DataFrame(chunk_records)

print("\nTotal Chunks:")
print(len(chunk_df))

print("\nChunk Dataset Shape:")
print(chunk_df.shape)

# Save chunk dataset
chunk_output_path = "data/processed/chunks.csv"
chunk_df.to_csv(chunk_output_path, index=False)

print(f"\nSaved chunk dataset: {chunk_output_path}")
print("\nTASK 2 PART 1 COMPLETE")