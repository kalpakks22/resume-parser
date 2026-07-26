from __future__ import annotations

import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from langchain_core.retrievers import BaseRetriever

from config import settings


class VectorStoreRepository:
    """
    Owns the vector store lifecycle: build, persist, load, and retrieve.

    Supports FAISS (default, in-memory + optional disk save) and
    Chroma (persistent by default).

    Usage:
        repo = VectorStoreRepository(embeddings)
        repo.build_from_documents(chunks)
        retriever = repo.as_retriever()
    """

    def __init__(
        self,
        embeddings: Embeddings,
        backend: str | None = None,
        persist_path: str | None = None,
    ):
        self._embeddings = embeddings
        self._backend = (backend or settings.vector_store_backend).lower()
        self._persist_path = persist_path or settings.vector_store_path
        self._store: VectorStore | None = None

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build_from_documents(self, chunks: list[Document]) -> None:
        if not chunks:
            print("No chunks to build vector store from.")
            raise ValueError("Cannot build vector store from empty chunk list.")

        if self._backend == "faiss":
            self._store = self._build_faiss(chunks)
        elif self._backend == "chroma":
            print(f"Using Chroma vector store with persistence at: {self._persist_path}")
            self._store = self._build_chroma(chunks)
        else:
            print(f"Unsupported vector store backend: '{self._backend}'")
            raise ValueError(f"Unsupported vector store backend: '{self._backend}'")

    def _build_faiss(self, chunks: list[Document]) -> VectorStore:
        from langchain_community.vectorstores import FAISS
        print(f"Building FAISS vector store with {len(chunks)} chunks")
        return FAISS.from_documents(chunks, self._embeddings)

    def _build_chroma(self, chunks: list[Document]) -> VectorStore:
        from langchain_community.vectorstores import Chroma
        print(f"Building Chroma vector store with {len(chunks)} chunks")
        return Chroma.from_documents(
            chunks,
            self._embeddings,
            persist_directory=self._persist_path,
        )

    # ------------------------------------------------------------------
    # Persist / load (FAISS only — Chroma persists automatically)
    # ------------------------------------------------------------------

    def save(self) -> None:
        if self._backend != "faiss":
            print("Chroma auto-persists, no need to save manually.")
            return  # Chroma auto-persists
        self._assert_built()
        Path(self._persist_path).mkdir(parents=True, exist_ok=True)
        self._store.save_local(self._persist_path)  # type: ignore[attr-defined]

    def load(self) -> None:
        if self._backend != "faiss":
            print("Chroma auto-persists, no need to load manually.")
            return
        from langchain_community.vectorstores import FAISS
        print(f"Loading FAISS vector store from: {self._persist_path}")
        if not Path(self._persist_path).exists():
            raise FileNotFoundError(
                f"No saved vector store found at: {self._persist_path}"
            )
        self._store = FAISS.load_local(
            self._persist_path,
            self._embeddings,
            allow_dangerous_deserialization=True,
        )

    # ------------------------------------------------------------------
    # Retriever
    # ------------------------------------------------------------------

    def as_retriever(self, k: int | None = None) -> BaseRetriever:
        print(f"Creating retriever with k={k or settings.retriever_k}")
        self._assert_built()
        print(f"Vector store backend: {self._backend}")
        return self._store.as_retriever(  # type: ignore[union-attr]
            search_kwargs={"k": k or settings.retriever_k}
        )

    def get_store(self) -> VectorStore:
        print("Accessing underlying vector store instance.")
        self._assert_built()
        print(f"Vector store backend: {self._backend}")
        return self._store  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _assert_built(self) -> None:
        if self._store is None:
            print("Vector store is not built yet.")
            raise RuntimeError(
                "Vector store is not built yet. "
                "Call build_from_documents() or load() first."
            )
