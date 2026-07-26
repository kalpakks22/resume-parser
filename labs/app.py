"""
labs/app.py — CLI test harness

Instantiates all layers manually so you can test the full pipeline
from the terminal without launching the Gradio UI.

Usage:
    # From project root:
    python labs/app.py path/to/resume.pdf

    # Or with a default sample path:
    python labs/app.py
"""

from __future__ import annotations

import sys
import os

# Allow running from labs/ or from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.providers.llm_provider import LLMProvider
from app.providers.embedding_provider import EmbeddingProvider
from app.services.resume_service import ResumeService
from app.services.chat_service import ChatService


def main() -> None:
    # ------------------------------------------------------------------
    # Resolve PDF path from CLI arg or prompt
    # ------------------------------------------------------------------
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
    else:
        pdf_path = input("Enter path to resume PDF: ").strip()

    if not os.path.exists(pdf_path):
        print(f"File not found: {pdf_path}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Bootstrap providers
    # ------------------------------------------------------------------
    print("Initialising providers...")
    embeddings = EmbeddingProvider().get_embeddings()
    llm = LLMProvider().get_llm()

    # ------------------------------------------------------------------
    # Ingest resume
    # ------------------------------------------------------------------
    print(f"Ingesting resume: {pdf_path}")
    resume_service = ResumeService(embeddings)
    resume_service.ingest_resume(pdf_path)
    print("Resume indexed. Starting chat loop (type 'exit' to quit, 'clear' to reset history).\n")

    # ------------------------------------------------------------------
    # Build chat service
    # ------------------------------------------------------------------
    chat_service = ChatService(
        retriever=resume_service.get_retriever(),
        llm=llm,
    )

    # ------------------------------------------------------------------
    # REPL loop
    # ------------------------------------------------------------------
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue

        if user_input.lower() == "exit":
            print("Goodbye.")
            break

        if user_input.lower() == "clear":
            chat_service.clear_history()
            print("Chat history cleared.\n")
            continue

        answer = chat_service.ask(user_input)
        print(f"Bot: {answer}\n")


if __name__ == "__main__":
    main()
