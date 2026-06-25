import os

from dotenv import load_dotenv
from huggingface_hub import InferenceClient

from rag_retriever import retrieve

# ===================================================
# LOAD TOKEN
# ===================================================

load_dotenv()

HF_TOKEN = os.getenv(
    "HF_TOKEN"
)

MODEL = "Qwen/Qwen2.5-7B-Instruct"

client = InferenceClient(
    model=MODEL,
    token=HF_TOKEN
)

# ===================================================
# PROMPT
# ===================================================

RAG_PROMPT_TEMPLATE = """
You are a financial analyst assistant for CrediTrust.

Your task is to answer questions about customer complaints.

Use ONLY the complaint excerpts below.

If the excerpts do not contain enough information,
say:

"I don't have enough information to answer that."

Do not invent information.

Context:

{context}

Question:

{question}

Answer:
"""


# ===================================================
# ASK LLM
# ===================================================

def ask_llm(
    prompt,
    max_tokens=300
):

    response = client.chat_completion(
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        max_tokens=max_tokens
    )

    return (
        response
        .choices[0]
        .message
        .content
    )


# ===================================================
# FULL RAG PIPELINE
# ===================================================

def rag_pipeline(
    question,
    top_k=5
):

    chunks = retrieve(
        question,
        top_k
    )

    context = "\n\n".join(
        [
            chunk["document"]
            for chunk in chunks
        ]
    )

    prompt = (
        RAG_PROMPT_TEMPLATE
        .format(
            context=context,
            question=question
        )
    )

    answer = ask_llm(
        prompt
    )

    return {
        "question": question,
        "answer": answer,
        "sources": chunks
    }


# ===================================================
# TEST
# ===================================================

if __name__ == "__main__":

    result = rag_pipeline(
        "Why are customers unhappy with credit cards?"
    )

    print("\nQUESTION\n")
    print(
        result["question"]
    )

    print("\nANSWER\n")
    print(
        result["answer"]
    )

    print("\nSOURCES\n")

    for s in result["sources"]:

        print(
            f"{s['score']:.4f}"
        )
        