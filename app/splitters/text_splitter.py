from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from config import settings


class TextSplitter:
    """
    Splits LangChain Documents into smaller chunks suitable for embedding.

    Uses RecursiveCharacterTextSplitter which tries to split on
    paragraphs, then sentences, then words — preserving semantic units.
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ):
        self._chunk_size = chunk_size or settings.chunk_size
        self._chunk_overlap = chunk_overlap or settings.chunk_overlap

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def split_documents(self, documents: list[Document]) -> list[Document]:
        if not documents:
            raise ValueError("No documents provided to split.")

        chunks = self._splitter.split_documents(documents)

        if not chunks:
            raise ValueError("Splitting produced no chunks — check chunk_size settings.")

        return chunks
