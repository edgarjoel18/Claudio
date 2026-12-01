import uuid
from pathlib import Path

from claudio.config import config
from claudio.observability.logging import get_logger

logger = get_logger(__name__)

def _current_session_path() -> Path:
   # lives next to the checkpointer db so both get wiped together if
   # memory.db_path ever changes
   return Path(config["memory"]["db_path"]).parent / "current_session"


def get_current_session() -> str:
   # resumes the last session id on disk so conversation history survives
   # a restart - falls back to starting a new one on first run
   current_session_path = _current_session_path()
   if current_session_path.exists():
       session_id = current_session_path.read_text().strip()
       logger.info(f"Resuming session: {session_id}")
       return session_id
   return new_session()

def new_session() -> str:
   session_id = str(uuid.uuid4())
   current_session_path = _current_session_path()
   current_session_path.parent.mkdir(exist_ok=True)
   current_session_path.write_text(session_id)
   logger.info(f"Started new session: {session_id}")
   return session_id

def switch_session(session_id: str) -> str:
   # no validation that session_id already exists - AsyncSqliteSaver just
   # starts a fresh thread if it doesn't
   current_session_path = _current_session_path()
   current_session_path.write_text(session_id)
   logger.info(f"Switched to session: {session_id}")
   return session_id