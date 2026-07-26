from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from config import settings


class LLMProvider:
    """
    Returns a configured LLM via init_chat_model — provider-agnostic.

    To switch providers, update LLM_MODEL_PROVIDER and LLM_MODEL_NAME
    in .env. No code changes needed.

    Supported providers (requires the relevant package installed):
      openai        → pip install langchain-openai
      anthropic     → pip install langchain-anthropic
      ollama        → pip install langchain-ollama
      google_vertexai → pip install langchain-google-vertexai
    """

    def __init__(
        self,
        model_name: str | None = None,
        model_provider: str | None = None,
        temperature: float | None = None,
    ):
        self._model_name = model_name or settings.llm_model_name
        self._model_provider = model_provider or settings.llm_model_provider
        self._temperature = temperature if temperature is not None else settings.llm_temperature

    def get_llm(self) -> BaseChatModel:
        try:
            return init_chat_model(
                model=self._model_name,
                model_provider=self._model_provider,
                temperature=self._temperature,
            )
        except ImportError as e:
            raise ImportError(
                f"Provider package for '{self._model_provider}' is not installed. "
                f"Run: pip install langchain-{self._model_provider}\n Original error: {e}"
            )