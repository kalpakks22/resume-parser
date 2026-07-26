from __future__ import annotations

from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever

from app.loaders.document_loader import DocumentLoader
from app.splitters.text_splitter import TextSplitter
from app.repositories.vector_store_repository import VectorStoreRepository


class ResumeService:
    """
    Orchestrates the full document ingestion pipeline:
        PDF file → DocumentLoader → TextSplitter → VectorStoreRepository

    A single instance is reused across the session; calling
    ingest_resume() again replaces the current vector store.

    Usage:
        svc = ResumeService(embeddings)
        svc.ingest_resume("path/to/resume.pdf")
        retriever = svc.get_retriever()
    """

    def __init__(self, embeddings: Embeddings):
        self._embeddings = embeddings
        self._loader = DocumentLoader()
        self._splitter = TextSplitter()
        self._repository: VectorStoreRepository | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ingest_resume(self, file_path: str | Path) -> None:
        """Load, split, and index a PDF resume. Replaces any previous index."""
        documents = self._loader.load_pdf(file_path)
        print(f"Loaded {len(documents)} documents from {file_path}")
        chunks = self._splitter.split_documents(documents)
        print(f"Split into {len(chunks)} chunks")

        repository = VectorStoreRepository(self._embeddings)
        print(f"Building vector store with {len(chunks)} chunks")
        repository.build_from_documents(chunks)

        self._repository = repository

    def get_retriever(self, k: int | None = None) -> BaseRetriever:
        self._assert_ingested()
        return self._repository.as_retriever(k=k)  # type: ignore[union-attr]

    def get_vector_store_repository(self) -> VectorStoreRepository:
        self._assert_ingested()
        return self._repository  # type: ignore[return-value]

    @property
    def is_ready(self) -> bool:
        return self._repository is not None

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _assert_ingested(self) -> None:
        if self._repository is None:
            raise RuntimeError(
                "No resume has been ingested yet. Call ingest_resume() first."
            )
