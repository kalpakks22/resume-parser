"""
Gradio UI entry point.

Run:
    python ui/gradio_app.py

The UI presents:
  - A PDF upload component that triggers resume ingestion.
  - A ChatInterface that streams Q&A against the uploaded resume.
"""

from __future__ import annotations

import sys
import os

# Allow running from the project root or from ui/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import gradio as gr

from app.providers.llm_provider import LLMProvider
from app.providers.embedding_provider import EmbeddingProvider
from app.services.resume_service import ResumeService
from app.services.chat_service import ChatService

# ---------------------------------------------------------------------------
# Shared state (module-level singletons — single-user Gradio app)
# ---------------------------------------------------------------------------

_embedding_provider = EmbeddingProvider()
_llm_provider = LLMProvider()

_embeddings = _embedding_provider.get_embeddings()
_llm = _llm_provider.get_llm()

_resume_service = ResumeService(_embeddings)
_chat_service: ChatService | None = None


# ---------------------------------------------------------------------------
# Event handlers
# ---------------------------------------------------------------------------

def handle_upload(file) -> str:
    """Called when the user uploads a PDF. Returns a status message."""
    global _chat_service

    if file is None:
        return "No file uploaded."

    try:
        print(f"Processing uploaded file: {file.name}")
        _resume_service.ingest_resume(file.name)
        retriever = _resume_service.get_retriever()
        _chat_service = ChatService(retriever=retriever, llm=_llm)
        return "✅ Resume uploaded and indexed. You can now ask questions below."
    except Exception as e:
        return f"❌ Error processing resume: {e}"


def handle_chat(message: str, history: list[dict] | None = None) -> str:
    """Called on each chat message. Returns the assistant reply."""
    if _chat_service is None:
        return "Please upload a resume first."

    try:
        print(f"Received message: {message}, Calling chat service...")
        return _chat_service.ask(message)
    except Exception as e:
        return f"Error: {e}"


def handle_clear() -> tuple[list, str]:
    """Clears conversation history and resets the status message."""
    if _chat_service is not None:
        _chat_service.clear_history()
    return [], ""


# ---------------------------------------------------------------------------
# UI layout
# ---------------------------------------------------------------------------

with gr.Blocks(title="Resume Chatbot", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 📄 Resume Chatbot")
    gr.Markdown(
        "Upload a PDF resume, then ask anything — skills, experience, "
        "education, contact info, and more."
    )

    with gr.Row():
        with gr.Column(scale=1):
            upload_component = gr.File(
                label="Upload Resume (PDF)",
                file_types=[".pdf"],
                type="filepath",
            )
            upload_status = gr.Textbox(
                label="Upload status",
                interactive=False,
                show_label=True,
            )
            clear_btn = gr.Button("🗑️ Clear chat history", variant="secondary")

        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="Chat", height=480)
            msg_input = gr.Textbox(
                label="Your question",
                placeholder="e.g. What are this candidate's core skills?",
                lines=2,
            )
            send_btn = gr.Button("Send", variant="primary")

    # Suggested starter questions
    gr.Examples(
        examples=[
            ["Summarise this resume in 3 bullet points."],
            ["What are the candidate's core technical skills?"],
            ["How many years of experience does this person have?"],
            ["What is the highest level of education listed?"],
            ["List all the companies this person has worked at."],
        ],
        inputs=msg_input,
        label="Suggested questions",
    )

    # ---------------------------------------------------------------------------
    # Wire up events
    # ---------------------------------------------------------------------------

    upload_component.change(
        fn=handle_upload,
        inputs=upload_component,
        outputs=upload_status,
    )

    def submit_message(message, history):
        if history is None:
            history = []

        reply = handle_chat(message, history)
        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": reply},
        ]
        return history, ""

    send_btn.click(
        fn=submit_message,
        inputs=[msg_input, chatbot],
        outputs=[chatbot, msg_input],
    )

    msg_input.submit(
        fn=submit_message,
        inputs=[msg_input, chatbot],
        outputs=[chatbot, msg_input],
    )

    clear_btn.click(
        fn=handle_clear,
        outputs=[chatbot, upload_status],
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )
