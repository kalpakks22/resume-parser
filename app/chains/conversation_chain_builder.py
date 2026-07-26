from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever

from config import settings

_CONDENSE_QUESTION_PROMPT = PromptTemplate.from_template(
    """Given the following conversation and a follow-up question, rephrase the \
follow-up question to be a standalone question.

Chat history:
{chat_history}

Follow-up question: {question}
Standalone question:"""
)

_QA_PROMPT = PromptTemplate.from_template(
    """You are a helpful assistant that answers questions strictly based on \
the provided resume content. If the answer is not in the resume, say \
"I couldn't find that information in the resume."

Context from resume:
{context}

Question: {question}

Answer:"""
)


class _ConversationalChain:
    """LCEL-based conversational retrieval chain with built-in sliding-window history."""

    def __init__(
        self,
        retriever: BaseRetriever,
        llm: BaseChatModel,
        max_history: int,
    ) -> None:
        self._retriever = retriever
        self._max_history = max_history
        self._history: list[tuple[str, str]] = []  # (human, ai) pairs
        self._condense_chain = _CONDENSE_QUESTION_PROMPT | llm | StrOutputParser()
        self._qa_chain = _QA_PROMPT | llm | StrOutputParser()

    def __call__(self, inputs: dict) -> dict:
        question: str = inputs["question"]
        print(f"Received question: '{question}'")
        # Condense the question using recent history (if any)
        recent = self._history[-self._max_history:]
        print(f"Recent history (up to {self._max_history} pairs): {recent}")
        if recent:
            history_str = "\n".join(f"Human: {h}\nAI: {a}" for h, a in recent)
            standalone = self._condense_chain.invoke(
                {"chat_history": history_str, "question": question}
            )
        else:
            print("No history, using original question as standalone.")
            standalone = question

        # Retrieve relevant chunks and build context
        docs = self._retriever.invoke(standalone)
        context = "\n\n".join(doc.page_content for doc in docs)

        # Generate the answer
        answer: str = self._qa_chain.invoke({"context": context, "question": question})

        self._history.append((question, answer))
        return {"answer": answer}

    def clear(self) -> None:
        self._history.clear()


class ConversationChainBuilder:
    """
    Wires a retriever and LLM into an LCEL-based conversational chain
    with a sliding-window history buffer.

    Usage:
        builder = ConversationChainBuilder()
        chain, memory = builder.build_with_fresh_memory(retriever=..., llm=...)
        result = chain({"question": "..."})
    """

    def __init__(self, max_history: int | None = None) -> None:
        self._max_history = max_history or settings.max_history_messages

    def build(
        self,
        retriever: BaseRetriever,
        llm: BaseChatModel,
    ) -> _ConversationalChain:
        return _ConversationalChain(retriever, llm, self._max_history)

    def build_with_fresh_memory(
        self,
        retriever: BaseRetriever,
        llm: BaseChatModel,
    ) -> tuple[_ConversationalChain, _ConversationalChain]:
        """Returns the chain and the same object as 'memory' (its clear() resets history)."""
        print("Building new conversation chain with fresh memory.")
        chain = _ConversationalChain(retriever, llm, self._max_history)
        return chain, chain
