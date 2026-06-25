import pandas as pd
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer

# =====================================================
# LOAD DATA
# =====================================================

print("Loading complaint embeddings...")

df = pd.read_parquet(
    "data/raw/complaint_embeddings.parquet"
)

print(f"Loaded {len(df):,} chunks")

# =====================================================
# EMBEDDINGS
# =====================================================

print("Converting embeddings...")

embeddings = np.vstack(
    df["embedding"].values
).astype("float32")

print("Embedding Shape:")
print(embeddings.shape)

# =====================================================
# BUILD FAISS INDEX
# =====================================================

print("Building FAISS index...")

faiss.normalize_L2(embeddings)

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(
    dimension
)

index.add(embeddings)

print(
    f"Index contains {index.ntotal:,} vectors"
)

# =====================================================
# LOAD EMBEDDING MODEL
# =====================================================

print("Loading embedding model...")

embed_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Model loaded")

# =====================================================
# RETRIEVER
# =====================================================

def retrieve(
    question,
    top_k=5
):

    q_embedding = embed_model.encode(
        question
    ).astype("float32")

    q_embedding = q_embedding.reshape(
        1,
        -1
    )

    faiss.normalize_L2(
        q_embedding
    )

    scores, indices = index.search(
        q_embedding,
        top_k
    )

    results = []

    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        row = df.iloc[idx]

        results.append(
            {
                "score": float(score),
                "id": row["id"],
                "document": row["document"],
                "metadata": row["metadata"]
            }
        )

    return results


# =====================================================
# TEST
# =====================================================

if __name__ == "__main__":

    question = (
        "Why are customers unhappy "
        "with credit cards?"
    )

    results = retrieve(
        question
    )

    print("\nTOP RESULTS\n")

    for i, r in enumerate(
        results,
        start=1
    ):

        print(
            f"\n--- Result {i} ---"
        )

        print(
            f"Score: {r['score']:.4f}"
        )

        print(
            r["document"][:600]
        )