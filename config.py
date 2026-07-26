from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    openai_api_key: str = Field(default="ollama_api_key", alias="LLM_MODEL_API_KEY")
    llm_model_name: str = Field(default="qwen2.5-coder:3b", alias="LLM_MODEL_NAME")
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")
    llm_model_provider: str = Field(default="ollama", alias="LLM_MODEL_PROVIDER")

    # Embeddings
    embedding_model_name: str = Field(
        default="qwen3-embedding:0.6b", alias="EMBEDDING_MODEL_NAME"
    )

    # Text splitting
    chunk_size: int = Field(default=1000, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, alias="CHUNK_OVERLAP")

    # Vector store
    vector_store_path: str = Field(default="./vector_store", alias="VECTOR_STORE_PATH")
    vector_store_backend: str = Field(default="chroma", alias="VECTOR_STORE_BACKEND")

    # Retriever
    retriever_k: int = Field(default=4, alias="RETRIEVER_K")

    # Chat memory
    memory_key: str = "chat_history"
    max_history_messages: int = Field(default=10, alias="MAX_HISTORY_MESSAGES")


settings = Settings()
