from rag_pipeline import rag_pipeline

test_questions = [

    "Why are customers unhappy with credit cards?",

    "What issues are customers reporting with money transfers?",

    "Why are customers requesting personal loans?",

    "What problems are customers facing with savings accounts?",

    "What customer service issues are frequently mentioned?",

    "Why are customers frustrated with interest rates?",

    "What complaints involve fraud or unauthorized transactions?",

    "What billing issues are customers reporting?",

    "Why are customers dissatisfied with dispute resolution?",

    "What is the current price of Bitcoin?"
]

for i, question in enumerate(
    test_questions,
    start=1
):

    print("\n" + "=" * 80)
    print(f"QUESTION {i}")
    print("=" * 80)

    result = rag_pipeline(question)

    print("\nQUESTION:")
    print(question)

    print("\nANSWER:")
    print(result["answer"])

    print("\nTOP SOURCE:")

    print(
        result["sources"][0]["document"][:300]
    )

    print("\n")
    