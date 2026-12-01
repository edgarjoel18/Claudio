from __future__ import annotations

from pathlib import Path

from langchain.tools import tool

from claudio.config import config
from claudio.skills.registry import SkillRegistry, SkillNotFoundError
from claudio.observability.logging import get_logger

logger = get_logger(__name__)

# one SkillRegistry shared for the process lifetime, built lazily on first
# call (not at import time) so Path.cwd() resolves to the target project
# dir, not the claudio package dir.
_registry: SkillRegistry | None = None

def get_registry() -> SkillRegistry:
   # skills_dir = config["skills"]["skills_dir"] resolved against cwd (the
   # project claudio was invoked from, not the claudio package itself)
   global _registry
   if _registry is None:
       skills_dir = Path.cwd() / config.get("skills", {}).get("skills_dir", ".claudio/skills")
       _registry = SkillRegistry(skills_dir)
       _registry.load()
       logger.info(f"SkillRegistry initialized from: {skills_dir}")
   return _registry


# called by factory.py at agent build time - plain function, not a tool

def build_skills_prompt() -> str:
   # triggers registry init and returns the metadata-only snippet appended
   # to SYSTEM_PROMPT, so the LLM knows what skills exist without paying
   # the token cost of their full bodies
   return get_registry().build_skills_prompt()

# the agent-callable tool (registered in factory.py's tools list)

@tool
def load_skill(name: str) -> str:
   """
   Load the full instructions for a skill by name.
   Call this when the user's request matches one of the skills listed in your system prompt.
   Returns the skill's step-by-step instructions and lists any available support files
   (scripts, templates, resources) that you can read using the read_file tool.
   """
   # result becomes part of the agent's reasoning context for this query
   # only - not permanently added to the system prompt or memory
   logger.info(f"Tool called: load_skill('{name}')")
   try:
       return get_registry().load_skill(name)
   except SkillNotFoundError as e:
       # plain string so the agent can recover and tell the user, instead
       # of raising an unhandled exception
       return str(e)
