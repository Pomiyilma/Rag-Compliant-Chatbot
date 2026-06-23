import pandas as pd
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

print("Loading chunk dataset...")
chunks_df = pd.read_csv("data/processed/chunks.csv")
print("\nChunk Dataset Shape:")
print(chunks_df.shape)

# -------------------------------------------------------------------------
# Load Embedding Model
# -------------------------------------------------------------------------
print("\nLoading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model loaded.")

# -------------------------------------------------------------------------
# Create ChromaDB
# -------------------------------------------------------------------------
Path("vector_store").mkdir(exist_ok=True)
client = chromadb.PersistentClient(path="vector_store")
collection = client.get_or_create_collection(name="complaint_chunks")

# -------------------------------------------------------------------------
# Generate Embeddings
# -------------------------------------------------------------------------
BATCH_SIZE = 500
texts = chunks_df["chunk_text"].tolist()
print(f"\nGenerating embeddings for {len(texts)} chunks...")

for start_idx in range(0, len(chunks_df), BATCH_SIZE):
    end_idx = min(start_idx + BATCH_SIZE, len(chunks_df))
    
    batch_df = chunks_df.iloc[start_idx:end_idx]
    batch_texts = batch_df["chunk_text"].tolist()
    
    # Generate vector embeddings for the current batch
    embeddings = model.encode(batch_texts, show_progress_bar=False)
    
    # Create unique string identifiers for ChromaDB
    ids = [f"chunk_{i}" for i in range(start_idx, end_idx)]
    
    metadatas = []
    for _, row in batch_df.iterrows():
        metadatas.append({
            "complaint_id": str(row["complaint_id"]),
            "product_category": str(row["product_category"]),
            "chunk_index": int(row["chunk_index"])
        })
        
    # Upsert vectors, metadata, and raw text chunks into ChromaDB
    collection.add(
        ids=ids,
        embeddings=embeddings.tolist(),
        documents=batch_texts,
        metadatas=metadatas
    )
    
    print(f"Processed {end_idx}/{len(chunks_df)}")

# -------------------------------------------------------------------------
# Verification
# -------------------------------------------------------------------------
print("\nStored Vectors:")
print(collection.count())

print("\nTASK 2 COMPLETE")