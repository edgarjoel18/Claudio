import os

from claudio.config import config
from claudio.observability.logging import get_logger

logger = get_logger(__name__)


# Default hosted proxy URL — not a secret (access is gated by the token the user
# supplies in CLAUDIO_API_KEY). Baking only the URL means users just set the token.
DEFAULT_PROXY_BASE = "https://claudio-proxy-x1y1.onrender.com/v1"


def _proxy_kwargs() -> dict:
    # CLAUDIO_API_KEY set -> route through the proxy (hosted URL unless
    # CLAUDIO_API_BASE overrides it). otherwise use OPENAI_API_KEY directly
    # (the owner/dev path - langchain picks that up on its own).
    proxy_api_key = os.getenv("CLAUDIO_API_KEY")
    if not proxy_api_key:
        return {}
    proxy_base_url = os.getenv("CLAUDIO_API_BASE", DEFAULT_PROXY_BASE)
    logger.info(f"Routing OpenAI calls through Claudio proxy at {proxy_base_url}")
    return {"base_url": proxy_base_url, "api_key": proxy_api_key}


def get_llm():
    llm_provider = config["llm"]["provider"]
    llm_model = config["llm"]["model"]
    logger.info(f"Using LLM provider: {llm_provider}, model: {llm_model}")

    if llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=llm_model)

    # anthropic doesn't go through the proxy - only openai calls need a key
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=llm_model, **_proxy_kwargs())


def get_embedder():
    embedding_provider = config["embeddings"]["provider"]
    embedding_model = config["embeddings"]["model"]
    logger.info(f"Using embeddings provider: {embedding_provider}, model: {embedding_model}")
    if embedding_provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name=embedding_model)
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=embedding_model, **_proxy_kwargs())
