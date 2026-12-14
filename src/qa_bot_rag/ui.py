"""Gradio UI and testable callback handlers for QA-Bot-RAG."""

from __future__ import annotations

from typing import Any

from qa_bot_rag.pipeline import PDFQASession, RAGPipeline


def handle_process_pdf(
    file_input: Any,
    pipeline: RAGPipeline,
) -> tuple[PDFQASession | None, str]:
    """Process an uploaded PDF and return ``(session, status_message)``."""
    if file_input is None:
        return None, "No PDF uploaded. Please select a PDF file first."

    try:
        session = pipeline.build_session(file_input)
        return (
            session,
            f"Processed '{session.source_name}' ({session.num_chunks} chunks). "
            "Ask questions below.",
        )
    except Exception as exc:
        return None, f"Error processing PDF: {exc}"


def handle_ask_question(question: str | None, session: PDFQASession | None) -> str:
    """Answer a question against the current ``PDFQASession``."""
    if session is None:
        return "Upload and process a PDF first."

    if not question or len(question.strip()) < session.config.min_question_length:
        return "Please ask a more specific question."

    try:
        response = session.ask(question)
        return response.format_text()
    except Exception as exc:
        return f"Error generating answer: {exc}"


def create_demo(pipeline: RAGPipeline | None = None) -> Any:
    """Construct the Gradio Blocks application without launching it."""
    import gradio as gr

    active_pipeline = pipeline or RAGPipeline()

    def _process(file_input: Any) -> tuple[PDFQASession | None, str]:
        return handle_process_pdf(file_input, active_pipeline)

    with gr.Blocks(title="PDF RAG Chatbot") as demo:
        gr.Markdown("## Chat with your PDF (RAG)")

        session_state = gr.State(None)

        pdf_file = gr.File(label="Upload PDF", file_types=[".pdf"])
        process_btn = gr.Button("Process PDF", variant="primary")
        status = gr.Textbox(label="Status", interactive=False)

        question = gr.Textbox(label="Ask a question", placeholder="What is this document about?")
        ask_btn = gr.Button("Ask")
        answer = gr.Textbox(label="Answer", lines=8, interactive=False)

        process_btn.click(_process, inputs=pdf_file, outputs=[session_state, status])
        question.submit(handle_ask_question, inputs=[question, session_state], outputs=answer)
        ask_btn.click(handle_ask_question, inputs=[question, session_state], outputs=answer)

    return demo
