from __future__ import annotations
import re
from pathlib import Path

from claudio.observability.logging import get_logger
logger = get_logger(__name__)


# Every skill package must have this file at its root.
# Folders inside skills_dir that lack this file are skipped entirely.
SKILL_FILENAME = "SKILL.md"

class SkillNotFoundError(Exception):
   pass


class SkillRegistry:
   # in-memory catalog of all skills found in skills_dir. each subfolder
   # needs a SKILL.md (frontmatter + instructions); scripts/, templates/,
   # resources/ are optional. "meta" is the parsed frontmatter, "body" is
   # everything after it (the instructions sent to the LLM), "skill_dir"
   # is kept so support files can be discovered later.

   def __init__(self, skills_dir: Path) -> None:
       self._skills_dir = skills_dir
       self._skills: dict[str, dict] = {}  # populated by load()

   # startup: scan disk and populate _skills

   def load(self) -> None:
       # called once at agent startup via get_registry() - safe to call
       # again to hot-reload if skills change on disk
       self._skills.clear()

       if not self._skills_dir.exists():
           logger.warning(f"skills_dir not found: {self._skills_dir}. No skills loaded.")
           return

       for skill_dir in self._skills_dir.iterdir():
           if not skill_dir.is_dir():
               continue  # skip stray files at the top level of skills_dir

           skill_file = skill_dir / SKILL_FILENAME
           if not skill_file.exists():
               logger.warning(f"Skipping {skill_dir.name}: no SKILL.md found")
               continue

           try:
               meta, body = _parse_skill_file(skill_file)
               # frontmatter "name" wins over the folder name if both exist -
               # that's the value the agent actually refers to
               name = meta.get("name", skill_dir.name)
               self._skills[name] = {
                   "meta": meta,       # dict of frontmatter fields
                   "body": body,       # raw instruction text (sent to LLM on activation)
                   "skill_dir": skill_dir,  # kept for support file discovery
               }
               logger.info(f"Loaded skill: {name}")
           except Exception as e:
               logger.error(f"Failed to load skill from {skill_dir.name}: {e}")

   # called at agent build time, injected into SYSTEM_PROMPT

   def build_skills_prompt(self) -> str:
       # metadata only (name, description, when_to_use), not the full body -
       # keeps the system prompt small. full instructions load on demand via
       # the load_skill tool (progressive disclosure).
       if not self._skills:
           return ""

       lines = ["=== Available Skills ==="]
       for name, skill in self._skills.items():
           meta = skill["meta"]
           description = meta.get("description", "No description provided.")
           when_to_use = meta.get("when_to_use", "")
           line = f"- {name}: {description}"
           if when_to_use:
               line += f" | when_to_use: {when_to_use}"
           lines.append(line)

       # tells the agent how to act once it recognises a matching skill
       lines.append(
           "\nWhen the user's request matches a skill, call load_skill(name) "
           "to get the full instructions before proceeding."
       )
       return "\n".join(lines)

   # called at query time, via the load_skill tool in skill_tools.py

   def load_skill(self, name: str) -> str:
       # returns the full SKILL.md body plus a listing of support files in
       # the skill's folder. files are listed but not read here - the agent
       # decides which ones it needs and reads them itself via read_file().
       if name not in self._skills:
           available = ", ".join(self._skills.keys()) or "none"
           raise SkillNotFoundError(
               f"Skill '{name}' not found. Available skills: {available}"
           )

       skill = self._skills[name]
       body = skill["body"]
       skill_dir: Path = skill["skill_dir"]

       support_files = _list_support_files(skill_dir)
       result = body
       if support_files:
           result += "\n\n--- Support Files Available ---\n"
           result += "\n".join(f"  {p}" for p in support_files)
           result += (
               "\nYou can read any of these files using the read_file tool "
               "if the skill instructions reference them."
           )

       return result

   @property
   def skill_names(self) -> list[str]:
       return list(self._skills.keys())

# module-level helpers (private to this file)

def _parse_skill_file(path: Path) -> tuple[dict, str]:
   # splits a SKILL.md into (frontmatter_dict, body_str). no frontmatter ->
   # whole file is the body, meta is empty (folder name becomes skill name).
   text = path.read_text(encoding="utf-8")

   match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)", text, re.DOTALL)
   if not match:
       return {}, text.strip()

   frontmatter_str = match.group(1)
   body = match.group(2).strip()
   meta = _parse_yaml(frontmatter_str)
   return meta, body

def _parse_yaml(text: str) -> dict:
   try:
       import yaml  # already a dependency via config.py
       return yaml.safe_load(text) or {}
   except ImportError:
       pass

   # fallback: flat "key: value" pairs only, no nesting or lists - enough
   # for the frontmatter fields we actually need
   result = {}
   for line in text.splitlines():
       if ":" in line:
           key, _, value = line.partition(":")
           result[key.strip()] = value.strip()
   return result

def _list_support_files(skill_dir: Path) -> list[str]:
   # every file in the skill folder except SKILL.md itself, recursive
   # (covers scripts/, templates/, resources/, ...)
   files = []
   for f in skill_dir.rglob("*"):
       if f.is_file() and f.name != SKILL_FILENAME:
           files.append(str(f))
   return files
