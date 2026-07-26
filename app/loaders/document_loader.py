import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


class DocumentLoader:
    """
    Loads a PDF file and returns a list of LangChain Document objects.

    Each page becomes one Document with metadata including
    the source path and page number.
    """

    def load_pdf(self, file_path: str | Path) -> list[Document]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a .pdf file, got: {path.suffix}")

        loader = PyPDFLoader(str(path))
        documents = loader.load()

        if not documents:
            raise ValueError(f"No content extracted from: {path}")

        return documents
