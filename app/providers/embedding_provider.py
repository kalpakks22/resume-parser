from langchain_openai import OpenAIEmbeddings
#from langchain_anthropic import AnthropicEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_core.embeddings import Embeddings
from config import settings


class EmbeddingProvider:
    """
    Provides a configured embeddings instance.

    To switch to HuggingFace embeddings, replace the body of
    get_embeddings() with HuggingFaceEmbeddings(model_name=...).
    """

    def __init__(self, model_name: str | None = None):
        self._model_name = model_name or settings.embedding_model_name

    def get_embeddings(self) -> Embeddings:
        print(f"Creating embeddings with model: {self._model_name}, api_key: {settings.openai_api_key}, provider: {settings.llm_model_provider}")
        # if settings.llm_model_provider.lower() == "anthropic":
        #     print(f"Using AnthropicEmbeddings with model: {self._model_name}")
        #     #return AnthropicEmbeddings(model=self._model_name)
        if settings.llm_model_provider.lower() == "openai":
            print(f"Using OpenAIEmbeddings with model: {self._model_name}")
            return OpenAIEmbeddings(
                model=self._model_name,
                openai_api_key=settings.openai_api_key,
            )
        else:
            print(f"Using OllamaEmbeddings with model: {self._model_name}")
            return OllamaEmbeddings(model=self._model_name)