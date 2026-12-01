import os

from claudio.config import config
from claudio.observability.logging import get_logger


logger = get_logger(__name__)


def _use_local_store() -> bool:
   # falls back to the in-memory store when qdrant isn't configured, so the
   # cli works with zero setup. explicit provider "local" forces it too.
   provider = config["vector_store"]["provider"]
   if provider == "local":
       return True
   return provider == "qdrant" and not os.getenv("QDRANT_URL")


def get_indexer():
   mode = config["rag"]["mode"]
   provider = config["vector_store"]["provider"]

   if _use_local_store():
       logger.info("Vector store: local in-memory (no Qdrant configured)")
       from .local_store import index_codebase
   elif mode == "hybrid" and provider == "qdrant":
       from .hybrid_qdrant import index_codebase
   elif provider == "qdrant":
       from .semantic_qdrant import index_codebase
   else:
       from .semantic_chroma import index_codebase

   return index_codebase


def get_index_inspector():
   # picks the matching show_index for whatever backend get_indexer() would pick
   mode = config["rag"]["mode"]
   provider = config["vector_store"]["provider"]

   if _use_local_store():
       from .local_store import show_index
   elif mode == "hybrid" and provider == "qdrant":
       from .hybrid_qdrant import show_index
   elif provider == "qdrant":
       from .semantic_qdrant import show_index
   else:
       from .semantic_chroma import show_index

   return show_index
