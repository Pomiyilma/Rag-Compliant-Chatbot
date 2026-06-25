import gradio as gr

from src.rag_pipeline import rag_pipeline


def ask_question(question):

    if not question.strip():
        return (
            "Please enter a question.",
            ""
        )

    result = rag_pipeline(question)

    answer = result["answer"]

    sources_text = ""

    for i, source in enumerate(
        result["sources"],
        start=1
    ):

        metadata = source.get(
            "metadata",
            {}
        )

        sources_text += (
            f"SOURCE {i}\n"
            f"Similarity Score: {source['score']:.4f}\n"
            f"Complaint ID: {source['id']}\n\n"
            f"{source['document']}\n\n"
            f"{'='*100}\n\n"
        )

    return answer, sources_text


def clear_all():

    return "", "", ""


with gr.Blocks(
    title="CrediTrust Complaint Analysis Assistant"
) as demo:

    gr.Markdown(
        """
# CrediTrust Complaint Analysis Assistant

### Retrieval-Augmented Generation (RAG) System

This application helps Customer Support, Product Managers,
and Compliance teams analyze CFPB complaint narratives.

The system retrieves relevant complaint evidence before
generating an answer.
"""
    )

    with gr.Row():

        question_box = gr.Textbox(
            label="Ask a Question",
            placeholder="Why are customers unhappy with credit cards?",
            lines=3
        )

    with gr.Row():

        ask_button = gr.Button(
            "Ask"
        )

        clear_button = gr.Button(
            "Clear"
        )

    answer_box = gr.Textbox(
        label="AI Generated Answer",
        lines=10
    )

    sources_box = gr.Textbox(
        label="Retrieved Source Chunks",
        lines=20
    )

    ask_button.click(
        fn=ask_question,
        inputs=question_box,
        outputs=[
            answer_box,
            sources_box
        ]
    )

    clear_button.click(
        fn=clear_all,
        outputs=[
            question_box,
            answer_box,
            sources_box
        ]
    )

demo.launch()