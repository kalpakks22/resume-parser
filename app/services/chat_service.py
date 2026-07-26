from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever

from app.chains.conversation_chain_builder import ConversationChainBuilder


class ChatService:
    """
    Manages the conversational Q&A chain over an ingested resume.

    Holds the chain and its memory so history accumulates across
    multiple ask() calls. Call clear_history() to start fresh
    (e.g. when a new resume is uploaded).

    Usage:
        svc = ChatService(retriever, llm)
        answer = svc.ask("Summarise this candidate's experience.")
        svc.clear_history()
    """

    def __init__(self, retriever: BaseRetriever, llm: BaseChatModel):
        self._builder = ConversationChainBuilder()
        self._chain, self._memory = self._builder.build_with_fresh_memory(
            retriever=retriever,
            llm=llm,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ask(self, question: str) -> str:
        """
        Send a question to the chain and return the answer string.

        Conversation history is maintained automatically by the
        underlying ConversationBufferWindowMemory.
        """
        print(f"Received question: '{question}'")
        if not question.strip():
            return "Please enter a question."

        print("Running conversation chain...")
        result = self._chain({"question": question})
        print(f"Chain result: {result}")
        return result.get("answer", "")

    def clear_history(self) -> None:
        """Reset conversation memory without rebuilding the chain."""
        self._chain.clear()

    def rebuild(self, retriever: BaseRetriever, llm: BaseChatModel) -> None:
        """
        Replace retriever and LLM (e.g. after a new resume upload)
        and reset history.
        """
        self._chain, self._memory = self._builder.build_with_fresh_memory(
            retriever=retriever,
            llm=llm,
        )
