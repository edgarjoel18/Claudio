from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langchain.agents.middleware import SummarizationMiddleware
from pathlib import Path

from claudio.config import config
from claudio.llm.factory import get_llm
from claudio.observability.logging import get_logger
logger = get_logger(__name__)

def get_checkpointer_db_path() -> str:
 # checkpointer is how langgraph persists per-thread conversation state
 # across turns (and across restarts, since it's on disk)
 checkpointer_db_path = config["memory"]["db_path"]
 Path(checkpointer_db_path).parent.mkdir(parents=True, exist_ok=True)
 logger.info(f"Using SQLite checkpointer at {checkpointer_db_path}")
 return checkpointer_db_path

def get_checkpointer() -> AsyncSqliteSaver:
 checkpointer_db_path = get_checkpointer_db_path()
 return AsyncSqliteSaver.from_conn_string(checkpointer_db_path)

def get_summarization_middleware() -> SummarizationMiddleware:
 # once a thread's history passes summarize_at_tokens, langchain
 # summarizes the older turns and keeps only the last keep_last_messages
 # verbatim - keeps long sessions from blowing the context window
 return SummarizationMiddleware(
     model=get_llm(),
     trigger=("tokens", config["memory"]["summarize_at_tokens"]),
     keep=("messages", config["memory"]["keep_last_messages"]),
 )